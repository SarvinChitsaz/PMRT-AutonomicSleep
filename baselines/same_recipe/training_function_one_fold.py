# Training function: one fold of one configuration and seed per call (resumable)
DIS, STG = idx.dis.to_numpy(np.int64), idx.stg.to_numpy(np.int64)

def run_name(cfg, seed): return f"pmrt_mt4_{cfg}_seed{seed}"

def run_fold(cfg, seed, k):
    C = CONFIGS[cfg]; L = C.get("L", 12); batch_seq = WINDOWS_PER_BATCH // L
    run = Path(ROOT) / "runs" / run_name(cfg, seed); run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({"config": cfg, "options": {k_: (list(v) if isinstance(v, tuple) else v) for k_, v in C.items()},
        "SEQ_LEN": L, "BATCH_SEQ": batch_seq, "N_FOLDS": N_FOLDS, "EPOCHS": EPOCHS, "PATIENCE": PATIENCE, "MIN_EPOCHS": MIN_EPOCHS,
        "LR": LR, "WD": WD, "PER_SUBJECT": PER_SUBJECT, "USE_AUG": USE_AUG, "USE_STAGE_HEAD": USE_STAGE_HEAD, "EMA_DECAY": EMA_DECAY,
        "SEED": seed, "FOLD_FILE_SEED": 42, "version": M.VERSION}, indent=1))
    fdir = run / f"fold{k}"
    if (fdir / "test_pred.csv").exists():
        print(f"{cfg}, seed {seed}, fold {k}: already finished - skipped"); return
    if C.get("baseline") == "cheng2023": return run_fold_cheng(cfg, seed, k)
    torch.manual_seed(seed + k); np.random.seed(seed + k)
    rows = M.fold_rows(idx, FOLD, k, N_FOLDS)
    tg = M.Targets(idx, rows["train"])
    yz = tg.encode()
    Y = {"hr": yz[:, 0], "rmssd": yz[:, 1], "dis": DIS, "stg": STG, "stress": STRESS}
    tr = M.SequenceBatches(X, Y, idx, rows["train"], batch_seq, DEV, L, PER_SUBJECT, train=True)
    va = M.SequenceBatches(X, Y, idx, rows["val"], 64, DEV, L, train=False)
    te = M.SequenceBatches(X, Y, idx, rows["test"], 64, DEV, L, train=False)
    print(f"\n===== {cfg} | seed {seed} | fold {k} | train {len(np.unique(REC[rows['train']]))} subj | "
          f"val {len(np.unique(REC[rows['val']]))} | test {len(np.unique(REC[rows['test']]))} =====")
    loss_fn = M.MultiTaskLoss(idx.iloc[rows["train"]], DEV, w_dis=C.get("w_dis", 0.5), w_stg=C.get("w_stg", 0.3), w_aux=C.get("w_aux", 0.0), w_stress=C.get("w_stress", 0.0))
    model = make_model(C, L).to(DEV)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    M.train_fold(model, tr, va, loss_fn, tg, DIS, STG, REC, fdir, epochs=EPOCHS, lr=LR, wd=WD,
                 patience=PATIENCE, min_epochs=MIN_EPOCHS, use_aug=USE_AUG, ema_decay=EMA_DECAY, stage_ckpt=C.get("stage_ckpt", False), mixup_alpha=C.get("mixup_alpha", 0.0))
    model.load_state_dict(torch.load(fdir / "best_stress.pt", map_location=DEV, weights_only=False)["model"])
    j, p = M.predict(model, te)
    model.load_state_dict(torch.load(fdir / "best_dis.pt", map_location=DEV, weights_only=False)["model"])
    j2, p2 = M.predict(model, te)
    assert (j == j2).all() and (j == np.sort(rows["test"])).all()
    if C.get("stage_ckpt", False):                                      # stage probabilities from the checkpoint with the best VALIDATION stage kappa
        model.load_state_dict(torch.load(fdir / "best_stage.pt", map_location=DEV, weights_only=False)["model"])
        j3, p3 = M.predict(model, te); assert (j == j3).all(); p["stg"] = p3["stg"]
    def _pred(ck, loader):
        model.load_state_dict(torch.load(fdir / ck, map_location=DEV, weights_only=False)["model"]); return M.predict(model, loader)
    jv, pv = _pred("best_stress.pt", va)                                # validation predictions (for choosing the smoothing width on validation only)
    if C.get("stage_ckpt", False): pv["stg"] = _pred("best_stage.pt", va)[1]["stg"]
    vout = idx.iloc[jv][["record", "t", "stg"] + M.REG].reset_index(drop=True)
    vout["hr_pred"], vout["rmssd_pred"] = tg.decode(pv["hr"], pv["rmssd"])
    for c, name in enumerate(M.STAGES): vout[f"p_{name}"] = pv["stg"][:, c]
    fdir.mkdir(parents=True, exist_ok=True); vout.to_csv(fdir / "val_pred.csv", index=False)
    out = idx.iloc[j][["record", "group", "t", "stage", "clipped", "dis", "stg"] + M.REG].reset_index(drop=True)
    out["fold"] = k
    out["hr_pred"], out["rmssd_pred"] = tg.decode(p["hr"], p["rmssd"])
    for c, name in enumerate(M.DISORDERS): out[f"p_{name}"] = p2["dis"][:, c]
    if "stg" in p:
        for c, name in enumerate(M.STAGES): out[f"p_{name}"] = p["stg"][:, c]
    if "stress" in p: out["stress_logit"] = p["stress"]
    out["mu_hr"], out["mu_rmssd"] = np.median(tg.raw[rows["train"]], 0)
    out.to_csv(fdir / "test_pred.csv", index=False)
    print(f"{cfg}, seed {seed}, fold {k} saved | finished folds: {[i for i in range(N_FOLDS) if (run / f'fold{i}' / 'test_pred.csv').exists()]}")


def run_fold_cheng(cfg, seed, k):
    """Cheng et al. 2023 (MML-DMS) with the PMRT training recipe. Level 1: one CNN per modality (EEG, chin EMG), each trained by
       the same train_fold (AdamW, OneCycle, EMA, augmentation, subject-balanced sampling, same loss, same checkpoints) on windows.
       Level 2: the fusion network (two hidden layers of 128) on the level-1 outputs (softmax of disorder and stage, HR, ln RMSSD of both CNNs)."""
    L = 12; fdir = Path(ROOT) / "runs" / run_name(cfg, seed) / f"fold{k}"; fdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed + k); np.random.seed(seed + k)
    rows = M.fold_rows(idx, FOLD, k, N_FOLDS)
    tg = M.Targets(idx, rows["train"]); yz = tg.encode()
    Y = {"hr": yz[:, 0], "rmssd": yz[:, 1], "dis": DIS, "stg": STG, "stress": STRESS}
    batch_seq = WINDOWS_PER_BATCH // L
    tr = M.SequenceBatches(X, Y, idx, rows["train"], batch_seq, DEV, L, PER_SUBJECT, train=True)
    sets = {p: M.SequenceBatches(X, Y, idx, rows[p], 64, DEV, L, train=False) for p in ("train", "val", "test")}
    loss_fn = M.MultiTaskLoss(idx.iloc[rows["train"]], DEV, w_dis=0.5, w_stg=0.3)
    print(f"\n===== {cfg} | seed {seed} | fold {k} | train {len(np.unique(REC[rows['train']]))} subj | val {len(np.unique(REC[rows['val']]))} | test {len(np.unique(REC[rows['test']]))} =====")
    Z, J = {p: [] for p in sets}, {}
    for name, ch in MODALITIES.items():
        print(f"  level 1 - {name.upper()} CNN")
        net = BaselineWrap(ModalityCNN(ch), False).to(DEV); mdir = fdir / f"level1_{name}"
        M.train_fold(net, tr, sets["val"], loss_fn, tg, DIS, STG, REC, mdir, epochs=EPOCHS, lr=LR, wd=WD, patience=PATIENCE,
                     min_epochs=MIN_EPOCHS, use_aug=USE_AUG, ema_decay=EMA_DECAY)
        net.load_state_dict(torch.load(mdir / "best_stress.pt", map_location=DEV, weights_only=False)["model"])
        for p, loader in sets.items():
            j, o = M.predict(net, loader); J[p] = j
            Z[p].append(np.concatenate([o["dis"], o["stg"], o["hr"][:, None], o["rmssd"][:, None]], 1).astype(np.float32))
        del net
    Z = {p: torch.from_numpy(np.concatenate(v, 1)) for p, v in Z.items()}
    T = {p: {"hr": torch.from_numpy(Y["hr"][J[p]]), "rmssd": torch.from_numpy(Y["rmssd"][J[p]]),
             "dis": torch.from_numpy(DIS[J[p]]), "stg": torch.from_numpy(STG[J[p]])} for p in Z}
    print("  level 2 - fusion NN on", Z["train"].shape[1], "level-1 outputs")
    fnet = FusionNN(Z["train"].shape[1]).to(DEV)
    wrap2 = lambda o: {"hr": o["hr"][:, 0], "rmssd": o["lrm"][:, 0], "dis": o["dis"], "stg": o["stg"]}
    opt = torch.optim.AdamW(fnet.parameters(), lr=1e-3, weight_decay=1e-3); best, bad, state = float("inf"), 0, None
    for ep in range(60):
        fnet.train()
        for b in torch.randperm(len(Z["train"])).split(1024):
            loss = loss_fn(wrap2(fnet(Z["train"][b].to(DEV))), {a: v[b].to(DEV) for a, v in T["train"].items()})[0]
            opt.zero_grad(); loss.backward(); opt.step()
        fnet.eval()
        with torch.no_grad(): vl = loss_fn(wrap2(fnet(Z["val"].to(DEV))), {a: v.to(DEV) for a, v in T["val"].items()})[0].item()
        if vl < best: best, bad, state = vl, 0, {a: v.clone() for a, v in fnet.state_dict().items()}
        else: bad += 1
        if bad >= 5 and ep >= 9: break
    fnet.load_state_dict(state); fnet.eval()
    def pred(p):
        with torch.no_grad(): o = wrap2(fnet(Z[p].to(DEV)))
        return o["hr"].float().cpu().numpy(), o["rmssd"].float().cpu().numpy(), F.softmax(o["dis"].float(), 1).cpu().numpy(), F.softmax(o["stg"].float(), 1).cpu().numpy()
    hv, rv, dv, sv = pred("val"); jv = J["val"]
    vout = idx.iloc[jv][["record", "t", "stg"] + M.REG].reset_index(drop=True)
    vout["hr_pred"], vout["rmssd_pred"] = tg.decode(hv, rv)
    for c, nm in enumerate(M.STAGES): vout[f"p_{nm}"] = sv[:, c]
    vout.to_csv(fdir / "val_pred.csv", index=False)
    ht, rt, dt, st = pred("test"); j = J["test"]; assert (j == np.sort(rows["test"])).all()
    out = idx.iloc[j][["record", "group", "t", "stage", "clipped", "dis", "stg"] + M.REG].reset_index(drop=True)
    out["fold"] = k
    out["hr_pred"], out["rmssd_pred"] = tg.decode(ht, rt)
    for c, nm in enumerate(M.DISORDERS): out[f"p_{nm}"] = dt[:, c]
    for c, nm in enumerate(M.STAGES): out[f"p_{nm}"] = st[:, c]
    out["mu_hr"], out["mu_rmssd"] = np.median(tg.raw[rows["train"]], 0)
    out.to_csv(fdir / "test_pred.csv", index=False)
    hs = [pd.read_csv(fdir / f"level1_{n_}" / "history.csv") for n_ in MODALITIES]
    pd.concat(hs, ignore_index=True).to_csv(fdir / "history.csv", index=False)          # both level-1 CNNs: used only for epochs and training time
    for ff in fdir.glob("level1_*/last.pt"): ff.unlink(missing_ok=True)
    print(f"{cfg}, seed {seed}, fold {k} saved")

print("run_fold(config, seed, fold) ready")