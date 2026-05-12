import argparse
import copy
import csv
import os
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

import aug
from preprompt import PrePrompt, prompt_pretrain_sample
from utils import process


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def to_torch_adj(mx, sparse):
    if sparse:
        return process.sparse_mx_to_torch_sparse_tensor(mx)
    return torch.FloatTensor(mx[np.newaxis])


class WeightedPrompt(nn.Module):
    def __init__(self, weightednum):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(1, weightednum), requires_grad=True)
        self.reset_parameters()

    def reset_parameters(self):
        self.weight[0][0].data.fill_(0.5)
        self.weight[0][1].data.fill_(0.4)
        self.weight[0][2].data.fill_(0.3)

    def forward(self, graph_embedding):
        return torch.mm(self.weight, graph_embedding)


class DownstreamFeaturePrompt(nn.Module):
    def __init__(self, prompt1, prompt2, prompt3):
        super().__init__()
        prompt = torch.cat((prompt1.detach(), prompt2.detach(), prompt3.detach()), 0)
        self.register_buffer("prompt", prompt)
        self.weightprompt = WeightedPrompt(3)

    def forward(self, feature):
        weight = self.weightprompt(self.prompt)
        return weight * feature


class DownstreamHiddenPrompt(nn.Module):
    def __init__(self, prompt1, prompt2, prompt3):
        super().__init__()
        prompt = torch.cat((prompt1.detach(), prompt2.detach(), prompt3.detach()), 0)
        self.register_buffer("prompt", prompt)
        self.weightprompt = WeightedPrompt(3)

    def forward(self, hidden_embs):
        weight = self.weightprompt(self.prompt)
        return weight * hidden_embs


class RandomHiddenPrompt(nn.Module):
    def __init__(self, hid_units):
        super().__init__()
        self.prompt = nn.Parameter(torch.FloatTensor(1, hid_units), requires_grad=True)
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.prompt)

    def forward(self, hidden_embs):
        return self.prompt * hidden_embs


class LearnableScalarWeight(nn.Module):
    def __init__(self, init_value):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(float(init_value)), requires_grad=True)

    def forward(self):
        return self.weight


def load_fewshot_splits(base_dir, dataset, shotnum, num_splits):
    fewshot_root = base_dir / "data" / f"fewshot_{dataset}" / f"{shotnum}-shot_{dataset}"
    if not fewshot_root.exists():
        raise FileNotFoundError(f"Few-shot path not found: {fewshot_root}")

    split_dirs = sorted(
        [path for path in fewshot_root.iterdir() if path.is_dir()],
        key=lambda path: int(path.name),
    )
    if not split_dirs:
        raise FileNotFoundError(f"No split directories found under: {fewshot_root}")

    if num_splits > 0:
        split_dirs = split_dirs[:num_splits]
    return split_dirs


def train_downstream_classifier(
    train_embs,
    train_lbls,
    nb_classes,
    args,
    device,
    feature_prompt=None,
    hidden_prompt=None,
    features=None,
    model=None,
    graph_data=None,
    idx_train_split=None,
):
    classifier = nn.Linear(train_embs.size(1), nb_classes).to(device)
    input_prompt_weight = LearnableScalarWeight(args.a5).to(device)
    fused_hidden_prompt_weight = LearnableScalarWeight(args.hidden_prompt_weight).to(device)
    down_prompt_weight = LearnableScalarWeight(args.down_prompt_weight).to(device)
    random_hidden_prompt = None
    if args.use_downstream_prompt == 1:
        random_hidden_prompt = RandomHiddenPrompt(train_embs.size(1)).to(device)

    opt_params = list(classifier.parameters())
    opt_params.extend(input_prompt_weight.parameters())
    opt_params.extend(fused_hidden_prompt_weight.parameters())
    opt_params.extend(down_prompt_weight.parameters())
    if feature_prompt is not None:
        opt_params.extend(feature_prompt.parameters())
    if hidden_prompt is not None:
        opt_params.extend(hidden_prompt.parameters())
    if random_hidden_prompt is not None:
        opt_params.extend(random_hidden_prompt.parameters())

    optimiser = torch.optim.Adam(
        opt_params,
        lr=args.downstream_lr,
        weight_decay=args.classifier_weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_state = None
    best_prompt_state = None
    best_hidden_prompt_state = None
    best_random_prompt_state = None
    best_input_prompt_weight_state = None
    best_fused_hidden_prompt_weight_state = None
    best_down_prompt_weight_state = None
    wait = 0

    for _ in range(args.downstream_epochs):
        classifier.train()
        input_prompt_weight.train()
        fused_hidden_prompt_weight.train()
        down_prompt_weight.train()
        if feature_prompt is not None:
            feature_prompt.train()
        if hidden_prompt is not None:
            hidden_prompt.train()
        if random_hidden_prompt is not None:
            random_hidden_prompt.train()
        optimiser.zero_grad()

        current_train_embs = train_embs
        if hidden_prompt is not None:
            current_train_embs = current_train_embs + fused_hidden_prompt_weight() * hidden_prompt(train_embs)
        if feature_prompt is not None:
            prompt_feature = feature_prompt(features)
            prompt_embeds = model.gcn(prompt_feature, graph_data["adj"], graph_data["sparse"], False)[0]
            current_train_embs = train_embs + input_prompt_weight() * prompt_embeds[idx_train_split]
            if hidden_prompt is not None:
                current_train_embs = current_train_embs + fused_hidden_prompt_weight() * hidden_prompt(train_embs)
        if random_hidden_prompt is not None:
            current_train_embs = current_train_embs + down_prompt_weight() * random_hidden_prompt(train_embs)

        logits = classifier(current_train_embs)
        loss = criterion(logits, train_lbls)

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = copy.deepcopy(classifier.state_dict())
            if feature_prompt is not None:
                best_prompt_state = copy.deepcopy(feature_prompt.state_dict())
            if hidden_prompt is not None:
                best_hidden_prompt_state = copy.deepcopy(hidden_prompt.state_dict())
            if random_hidden_prompt is not None:
                best_random_prompt_state = copy.deepcopy(random_hidden_prompt.state_dict())
            best_input_prompt_weight_state = copy.deepcopy(input_prompt_weight.state_dict())
            best_fused_hidden_prompt_weight_state = copy.deepcopy(fused_hidden_prompt_weight.state_dict())
            best_down_prompt_weight_state = copy.deepcopy(down_prompt_weight.state_dict())
            wait = 0
        else:
            wait += 1

        loss.backward()
        optimiser.step()

        if wait >= args.downstream_patience:
            break

    if best_state is None:
        raise RuntimeError("Downstream classifier training failed.")

    classifier.load_state_dict(best_state)
    input_prompt_weight.load_state_dict(best_input_prompt_weight_state)
    fused_hidden_prompt_weight.load_state_dict(best_fused_hidden_prompt_weight_state)
    down_prompt_weight.load_state_dict(best_down_prompt_weight_state)
    if feature_prompt is not None and best_prompt_state is not None:
        feature_prompt.load_state_dict(best_prompt_state)
    if hidden_prompt is not None and best_hidden_prompt_state is not None:
        hidden_prompt.load_state_dict(best_hidden_prompt_state)
    if random_hidden_prompt is not None and best_random_prompt_state is not None:
        random_hidden_prompt.load_state_dict(best_random_prompt_state)

    return (
        classifier,
        feature_prompt,
        hidden_prompt,
        random_hidden_prompt,
        input_prompt_weight,
        fused_hidden_prompt_weight,
        down_prompt_weight,
    )


def append_result_csv(csv_path, row):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="") as handle:
        writer = csv.writer(handle, dialect="excel")
        if not file_exists:
            writer.writerow(
                [
                    "dataset",
                    "shotnum",
                    "seed",
                    "pretrain_lr",
                    "downstream_lr",
                    "hid_units",
                    "a1",
                    "a2",
                    "a3",
                    "a4",
                    "a5",
                    "use_downstream_prompt",
                    "prompt_init_file",
                    "mean_acc",
                    "std_acc",
                ]
            )
        writer.writerow(row)


def resolve_shot_list(args):
    if args.shot_start is not None or args.shot_end is not None:
        if args.shot_start is None or args.shot_end is None:
            raise ValueError("shot_start and shot_end must be provided together")
        if args.shot_start > args.shot_end:
            raise ValueError("shot_start must be <= shot_end")
        return list(range(args.shot_start, args.shot_end + 1))
    return [args.shotnum]


def train_pretrain_model(model, optimiser, graph_data, features, nb_nodes, args, device):
    best_loss = float("inf")
    best_epoch = -1
    wait = 0
    best_state = None

    for epoch in range(args.pretrain_epochs):
        model.train()
        optimiser.zero_grad()

        idx = np.random.permutation(nb_nodes)
        shuf_fts = features[:, idx, :]
        lbl_1 = torch.ones(1, nb_nodes, device=device)
        lbl_2 = torch.zeros(1, nb_nodes, device=device)
        lbl = torch.cat((lbl_1, lbl_2), 1)

        loss = model(
            features,
            shuf_fts,
            graph_data["aug_features1edge"],
            graph_data["aug_features2edge"],
            graph_data["aug_features1mask"],
            graph_data["aug_features2mask"],
            graph_data["adj"],
            graph_data["aug_adj1edge"],
            graph_data["aug_adj2edge"],
            graph_data["aug_adj1mask"],
            graph_data["aug_adj2mask"],
            graph_data["sparse"],
            None,
            None,
            None,
            lbl=lbl,
        )
        print(f"Pretrain Epoch {epoch + 1:04d} | Loss {loss.item():.6f}")

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_epoch = epoch
            wait = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        loss.backward()
        optimiser.step()

        if wait >= args.pretrain_patience:
            print("Pretrain early stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError("Pretraining failed to produce a valid checkpoint.")

    model.load_state_dict(best_state)
    print(f"Loaded best pretrain epoch: {best_epoch}")
    return best_loss


def build_graph_data(dataset, drop_percent, sparse, device):
    adj, features, labels, idx_train, idx_val, idx_test = process.load_data(dataset)
    features, _ = process.preprocess_features(features)
    negative_sample = prompt_pretrain_sample(adj, 200)

    features = torch.FloatTensor(features[np.newaxis])
    aug_features1edge = features
    aug_features2edge = features
    aug_adj1edge = aug.aug_random_edge(adj, drop_percent=drop_percent)
    aug_adj2edge = aug.aug_random_edge(adj, drop_percent=drop_percent)

    aug_features1mask = aug.aug_random_mask(features, drop_percent=drop_percent)
    aug_features2mask = aug.aug_random_mask(features, drop_percent=drop_percent)
    aug_adj1mask = adj
    aug_adj2mask = adj

    adj = process.normalize_adj(adj + sp.eye(adj.shape[0]))
    aug_adj1edge = process.normalize_adj(aug_adj1edge + sp.eye(aug_adj1edge.shape[0]))
    aug_adj2edge = process.normalize_adj(aug_adj2edge + sp.eye(aug_adj2edge.shape[0]))
    aug_adj1mask = process.normalize_adj(aug_adj1mask + sp.eye(aug_adj1mask.shape[0]))
    aug_adj2mask = process.normalize_adj(aug_adj2mask + sp.eye(aug_adj2mask.shape[0]))

    labels = torch.FloatTensor(labels[np.newaxis]).to(device)
    idx_train = torch.LongTensor(idx_train).to(device)
    idx_val = torch.LongTensor(idx_val).to(device)
    idx_test = torch.LongTensor(idx_test).to(device)

    return {
        "adj": to_torch_adj(adj, sparse).to(device),
        "aug_adj1edge": to_torch_adj(aug_adj1edge, sparse).to(device),
        "aug_adj2edge": to_torch_adj(aug_adj2edge, sparse).to(device),
        "aug_adj1mask": to_torch_adj(aug_adj1mask, sparse).to(device),
        "aug_adj2mask": to_torch_adj(aug_adj2mask, sparse).to(device),
        "aug_features1edge": aug_features1edge.to(device),
        "aug_features2edge": aug_features2edge.to(device),
        "aug_features1mask": aug_features1mask.to(device),
        "aug_features2mask": aug_features2mask.to(device),
        "features": features.to(device),
        "labels": labels,
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "negative_sample": negative_sample,
        "sparse": sparse,
        "nb_nodes": features.shape[1],
        "ft_size": features.shape[2],
        "nb_classes": labels.shape[2],
    }


def parse_args():
    parser = argparse.ArgumentParser("Cora pretrain prompt only runner")
    parser.add_argument("--dataset", type=str, default="cora", help="dataset name")
    parser.add_argument("--aug_type", type=str, default="edge", help="kept for compatibility")
    parser.add_argument("--drop_percent", type=float, default=0.1, help="augmentation drop percent")
    parser.add_argument("--seed", type=int, default=39, help="random seed")
    parser.add_argument("--gpu", type=int, default=2, help="gpu id")
    parser.add_argument("--save_name", type=str, default="modelset/cora.pkl", help="checkpoint path")
    parser.add_argument("--pretrain_epochs", type=int, default=1100, help="pretraining epochs")
    parser.add_argument("--pretrain_patience", type=int, default=20, help="pretraining early stop patience")
    parser.add_argument("--pretrain_lr", type=float, default=1e-4, help="pretraining learning rate")
    parser.add_argument("--downstream_epochs", type=int, default=200, help="few-shot classifier epochs")
    parser.add_argument("--downstream_patience", type=int, default=30, help="few-shot early stop patience")
    parser.add_argument("--downstream_lr", type=float, default=1e-2, help="few-shot classifier learning rate")
    parser.add_argument("--classifier_weight_decay", type=float, default=0.0, help="few-shot classifier weight decay")
    parser.add_argument("--hid_units", type=int, default=256, help="hidden dimension")
    parser.add_argument("--num_layers_num", type=int, default=1, help="gcn layer number")
    parser.add_argument("--gcn_dropout", type=float, default=0.3, help="gcn dropout used in LP branch")
    parser.add_argument("--a1", type=float, default=0.5, help="DGI loss weight")
    parser.add_argument("--a2", type=float, default=0.5, help="GraphCL loss weight")
    parser.add_argument("--a3", type=float, default=0.1, help="LP loss weight")
    parser.add_argument("--a4", type=float, default=1.5, help="prompt branch weight during pretraining")
    parser.add_argument("--a5", type=float, default=1.0, help="input prompt weight in few-shot stage")
    parser.add_argument("--hidden_prompt_weight", type=float, default=1.0, help="fused hidden prompt weight")
    parser.add_argument("--down_prompt_weight", type=float, default=0.01, help="downstream hidden prompt weight")
    parser.add_argument("--shotnum", type=int, default=1, help="few-shot setting")
    parser.add_argument("--shot_start", type=int, default=1, help="inclusive start of shot range")
    parser.add_argument("--shot_end", type=int, default=10, help="inclusive end of shot range")
    parser.add_argument("--num_splits", type=int, default=100, help="number of few-shot splits to evaluate")
    parser.add_argument(
        "--use_downstream_prompt",
        type=int,
        default=0,
        choices=[0, 1],
        help="whether to add downstream prompt vector",
    )
    parser.add_argument(
        "--prompt_vectors_file",
        type=str,
        default="best_prompt_vectors.pt",
        help="optional external prompt vector file used for pretrain initialization",
    )
    parser.add_argument("--result_csv", type=str, default="", help="csv path for few-shot results")
    return parser.parse_args()


def main():
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    os.chdir(base_dir)

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if not torch.cuda.is_available():
        raise RuntimeError("preprompt.PrePrompt requires CUDA because it calls .cuda() internally.")

    device = torch.device("cuda")
    set_seed(args.seed)

    print("-" * 100)
    print(args)
    print(f"device={device}")
    print("-" * 100)

    graph_data = build_graph_data(args.dataset, args.drop_percent, sparse=True, device=device)
    features = graph_data["features"]
    labels = graph_data["labels"]
    idx_test = graph_data["idx_test"]

    print("adj", graph_data["adj"].shape)
    print("feature", features.shape)

    model = PrePrompt(
        graph_data["ft_size"],
        args.hid_units,
        "prelu",
        graph_data["negative_sample"],
        args.a1,
        args.a2,
        args.a3,
        args.a4,
        args.num_layers_num,
        args.gcn_dropout,
        args.prompt_vectors_file or None,
    ).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.pretrain_lr, weight_decay=0.0)

    train_pretrain_model(
        model=model,
        optimiser=optimiser,
        graph_data=graph_data,
        features=features,
        nb_nodes=graph_data["nb_nodes"],
        args=args,
        device=device,
    )

    model.eval()
    save_path = Path(args.save_name)
    if not save_path.is_absolute():
        save_path = base_dir / save_path
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Saved checkpoint to: {save_path}")

    embeds, _ = model.embed(features, graph_data["adj"], graph_data["sparse"], None, False)
    embeds = embeds[0]
    test_embs = embeds[idx_test]
    test_lbls = torch.argmax(labels[0, idx_test], dim=1)
    for param in model.gcn.parameters():
        param.requires_grad_(False)

    if args.result_csv:
        result_csv = Path(args.result_csv)
        if not result_csv.is_absolute():
            result_csv = base_dir / result_csv
    else:
        result_csv = base_dir / "data" / f"{args.dataset}_fewshot_pretrain_prompt_only.csv"

    shot_list = resolve_shot_list(args)
    all_results = []
    prompt_init_file = args.prompt_vectors_file or "None"
    print(
        f"use_downstream_prompt={args.use_downstream_prompt}, "
        f"pretrain prompt weight a4={args.a4}, downstream prompt weight a5={args.a5}, "
        f"fused hidden prompt weight={args.hidden_prompt_weight}, "
        f"downstream hidden prompt weight={args.down_prompt_weight}"
    )

    for shotnum in shot_list:
        split_dirs = load_fewshot_splits(base_dir, args.dataset, shotnum, args.num_splits)
        accs = []

        for split_dir in split_dirs:
            idx_train_split = torch.load(split_dir / "idx.pt", map_location=device).long().to(device)
            train_lbls = torch.load(split_dir / "labels.pt", map_location=device).long().squeeze().to(device)
            train_embs = embeds[idx_train_split]

            feature_prompt = None
            hidden_prompt = None
            if args.use_downstream_prompt == 1:
                feature_prompt = DownstreamFeaturePrompt(
                    model.dgiprompt.prompt,
                    model.graphcledgeprompt.prompt,
                    model.lpprompt.prompt,
                ).to(device)
                hidden_prompt = DownstreamHiddenPrompt(
                    model.dgi.prompt,
                    model.graphcledge.prompt,
                    model.lp.prompt,
                ).to(device)

            (
                classifier,
                feature_prompt,
                hidden_prompt,
                random_hidden_prompt,
                input_prompt_weight,
                fused_hidden_prompt_weight,
                down_prompt_weight,
            ) = train_downstream_classifier(
                train_embs,
                train_lbls,
                graph_data["nb_classes"],
                args,
                device,
                feature_prompt=feature_prompt,
                hidden_prompt=hidden_prompt,
                features=features,
                model=model,
                graph_data=graph_data,
                idx_train_split=idx_train_split,
            )

            classifier.eval()
            input_prompt_weight.eval()
            fused_hidden_prompt_weight.eval()
            down_prompt_weight.eval()
            if hidden_prompt is not None:
                hidden_prompt.eval()
            if random_hidden_prompt is not None:
                random_hidden_prompt.eval()

            with torch.no_grad():
                current_test_embs = test_embs
                if hidden_prompt is not None:
                    current_test_embs = current_test_embs + fused_hidden_prompt_weight() * hidden_prompt(test_embs)
                if feature_prompt is not None:
                    prompt_feature = feature_prompt(features)
                    prompt_embeds = model.gcn(prompt_feature, graph_data["adj"], graph_data["sparse"], False)[0]
                    current_test_embs = test_embs + input_prompt_weight() * prompt_embeds[idx_test]
                    if hidden_prompt is not None:
                        current_test_embs = current_test_embs + fused_hidden_prompt_weight() * hidden_prompt(test_embs)
                if random_hidden_prompt is not None:
                    current_test_embs = current_test_embs + down_prompt_weight() * random_hidden_prompt(test_embs)

                logits = classifier(current_test_embs)
                preds = torch.argmax(logits, dim=1)
                acc = (preds == test_lbls).float().mean().item() * 100.0
                accs.append(acc)

            print(f"Shot {shotnum:>2d} | Split {split_dir.name:>3s} | Test Acc {acc:.4f}")

        accs = np.array(accs, dtype=np.float64)
        shot_mean = float(accs.mean())
        shot_std = float(accs.std(ddof=0))
        all_results.append((shotnum, shot_mean, shot_std))

        print("-" * 100)
        print(f"Shot {shotnum}")
        print(f"Mean Acc: {shot_mean:.4f}")
        print(f"Std  Acc: {shot_std:.4f}")
        print("-" * 100)

        append_result_csv(
            result_csv,
            [
                args.dataset,
                shotnum,
                args.seed,
                args.pretrain_lr,
                args.downstream_lr,
                args.hid_units,
                args.a1,
                args.a2,
                args.a3,
                args.a4,
                args.a5,
                args.use_downstream_prompt,
                prompt_init_file,
                shot_mean,
                shot_std,
            ],
        )

    print("Shot Summary")
    for shotnum, shot_mean, shot_std in all_results:
        print(f"{shotnum}-shot | Mean {shot_mean:.4f} | Std {shot_std:.4f}")
    print(f"Result saved to: {result_csv}")


if __name__ == "__main__":
    main()
