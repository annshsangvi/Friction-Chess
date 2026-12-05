"""Fine-tune Maia-2 on ONE player's own moves (experimental).

Uses only the player's older games (chronological split, same as the
benchmark), validates on their most recent games, and keeps the epoch with the
best validation loss. Reports top-1 accuracy and log-loss before and after so
you can see whether personalisation actually helped.

Modes (GUESS at what works best with ~1k games; try them and compare):
  embedding  only the rating embedding (closest to Maia4All's last step; tiny, safe)
  head       rating embedding + final layer norm + move head
  full       everything, low learning rate (most capacity, most overfit risk)

Example (Mac, Apple GPU):
  python finetune_maia2.py --pgn ../AV959_combined.pgn --player AV959 --mode head --device mps
"""

from __future__ import annotations

import argparse
import math
import random

import chess
import torch

from pgn_data import load_player_games


def encode(positions, elo_self, elo_oppo, prepared, preprocessing):
    from maia2.utils import mirror_move
    all_moves_dict, elo_dict, _ = prepared
    X, S, O, L, Y = [], [], [], [], []
    for p in positions:
        x, s, o, legal = preprocessing(p.fen, p.player_elo or elo_self, p.other_elo or elo_oppo,
                                       elo_dict, all_moves_dict)
        mv = p.move if chess.Board(p.fen).turn == chess.WHITE else mirror_move(p.move)
        if mv not in all_moves_dict:
            continue
        X.append(x); S.append(s); O.append(o); L.append(legal.bool()); Y.append(all_moves_dict[mv])
    return (torch.stack(X), torch.tensor(S), torch.tensor(O), torch.stack(L), torch.tensor(Y))


def evaluate(net, data, device, bs=512):
    net.eval()
    X, S, O, L, Y = data
    nll, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(Y), bs):
            logits, _, _ = net(X[i:i+bs].to(device), S[i:i+bs].to(device), O[i:i+bs].to(device))
            logits = logits.masked_fill(~L[i:i+bs].to(device), float("-inf"))
            y = Y[i:i+bs].to(device)
            nll += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(-1) == y).sum().item()
    return nll / len(Y), correct / len(Y)


def main():
    from maia2 import inference, model as maia_model
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--player", required=True)
    ap.add_argument("--maia-type", choices=["blitz", "rapid"], default="blitz")
    ap.add_argument("--mode", choices=["embedding", "head", "full"], default="head")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, help="default: 1e-3 embedding, 3e-4 head, 3e-5 full")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--min-ply", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", help="checkpoint path (default: <player>_maia2_<mode>.pt)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)

    games = load_player_games(args.pgn, args.player)
    train_g, test_g = games.split(args.test_fraction)
    elo = games.median_elo or 1500
    train_pos = [p for p in train_g.positions(args.min_ply) if p.mover_is_player]
    test_pos = [p for p in test_g.positions(args.min_ply) if p.mover_is_player]
    print(f"{args.player}: {len(train_g.games)} train games / {len(test_g.games)} test games, "
          f"{len(train_pos)} / {len(test_pos)} of their moves, median rating {elo}")

    net = maia_model.from_pretrained(type=args.maia_type, device=args.device)
    device = next(net.parameters()).device
    prepared = inference.prepare()
    train = encode(train_pos, elo, elo, prepared, inference.preprocessing)
    test = encode(test_pos, elo, elo, prepared, inference.preprocessing)

    nll0, acc0 = evaluate(net, test, device)
    print(f"base Maia-2 on held-out games: top-1 {acc0:.1%}, log-loss {nll0:.3f}")

    for p in net.parameters():
        p.requires_grad = args.mode == "full"
    if args.mode in ("embedding", "head"):
        trainable = [net.elo_embedding]
        if args.mode == "head":
            trainable += [net.last_ln, net.fc_1]
        for m in trainable:
            for p in m.parameters():
                p.requires_grad = True
    lr = args.lr or {"embedding": 1e-3, "head": 3e-4, "full": 3e-5}[args.mode]
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)

    best = (nll0, None)
    X, S, O, L, Y = train
    for epoch in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(len(Y))
        total = 0.0
        for i in range(0, len(Y), args.batch_size):
            idx = perm[i:i+args.batch_size]
            logits, _, _ = net(X[idx].to(device), S[idx].to(device), O[idx].to(device))
            logits = logits.masked_fill(~L[idx].to(device), float("-inf"))
            loss = torch.nn.functional.cross_entropy(logits, Y[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        nll, acc = evaluate(net, test, device)
        print(f"epoch {epoch}: train loss {total/len(Y):.3f} | held-out top-1 {acc:.1%}, log-loss {nll:.3f}")
        if nll < best[0]:
            best = (nll, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})

    out = args.out or f"{args.player}_maia2_{args.mode}.pt"
    if best[1] is None:
        print("Fine-tuning never beat the base model on held-out games; no checkpoint written.")
        return
    torch.save({"model_state_dict": best[1], "maia_type": args.maia_type, "player": args.player,
                "median_elo": elo, "mode": args.mode, "base_nll": nll0, "best_nll": best[0]}, out)
    print(f"saved {out} (held-out log-loss {nll0:.3f} -> {best[0]:.3f}, "
          f"perplexity {math.exp(nll0):.2f} -> {math.exp(best[0]):.2f})")


if __name__ == "__main__":
    main()
