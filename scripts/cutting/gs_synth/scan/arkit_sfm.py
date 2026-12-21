"""[ours, using COLMAP (Schönberger & Frahm, CVPR 2016) via pycolmap] Re-solve the camera poses of an iPhone scan
(iphone_to_scan.py) by structure from motion, keeping each frame's ARKit intrinsics, then put the result back in the
ARKit world frame so to_robot.json still applies. Runs on super (CPU).

Input : <scan> (samples.jsonl with T_base_link = camera→world (ARKit, OpenCV axes) and per-row K; NNNN_wrist.jpg 960×720)
        --knn k (pairs: each image with its k nearest cameras whose viewing directions differ < --max-angle deg,
        plus ±--seq neighbours in capture order)
Steps : SIFT (one PINHOLE camera per image = its ARKit K, held fixed) → match the pairs → incremental mapping with
        intrinsics fixed → largest model → similarity (Umeyama) from SfM camera centres to ARKit centres
Output: <out scan>: images linked, samples.jsonl with T_base_link = SfM pose in the ARKit frame ("pose": "sfm"),
        or the ARKit pose where SfM did not register the image ("pose": "arkit"); other files linked.
        <out scan>/sfm/: database.db, sparse model, pairs.txt, report.json (registered, reprojection error,
        per-image rotation / centre change vs ARKit, similarity scale)
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pycolmap


def umeyama(src, dst):
    """s, R, t with dst ≈ s·R·src + t"""
    ms, md = src.mean(0), dst.mean(0); a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scan"); ap.add_argument("out")
    ap.add_argument("--knn", type=int, default=20); ap.add_argument("--max-angle", type=float, default=45)
    ap.add_argument("--seq", type=int, default=3); ap.add_argument("--max-features", type=int, default=8192)
    a = ap.parse_args(); scan, out = Path(a.scan), Path(a.out)
    if out.exists(): shutil.rmtree(out)
    sfm = out / "sfm"; sfm.mkdir(parents=True)
    S = [json.loads(l) for l in open(scan / "samples.jsonl")]
    names = [s["files"]["wrist"] for s in S]
    T = np.array([s["T_base_link"] for s in S]); C = T[:, :3, 3]; Vd = T[:, :3, 2]          # centres, viewing directions

    # pairs from the ARKit poses
    pairs = set(); n = len(S)
    for i in range(n):
        for j in range(i + 1, min(n, i + a.seq + 1)): pairs.add((i, j))
        ok = np.degrees(np.arccos(np.clip(Vd @ Vd[i], -1, 1))) < a.max_angle; ok[i] = False
        cand = np.nonzero(ok)[0]; cand = cand[np.argsort(np.linalg.norm(C[cand] - C[i], axis=1))[:a.knn]]
        for j in cand: pairs.add((min(i, j), max(i, j)))
    with open(sfm / "pairs.txt", "w") as f:
        for i, j in sorted(pairs): f.write(f"{names[i]} {names[j]}\n")
    print(f"{n} images, {len(pairs)} pairs", flush=True)

    # features, one camera per image with its ARKit K
    db = sfm / "database.db"
    ro = pycolmap.ImageReaderOptions(); ro.camera_model = "PINHOLE"
    eo = pycolmap.FeatureExtractionOptions(); eo.sift.max_num_features = a.max_features; eo.num_threads = 20
    pycolmap.extract_features(db, scan, image_names=names, camera_mode=pycolmap.CameraMode.PER_IMAGE,
                              reader_options=ro, extraction_options=eo, device=pycolmap.Device.cpu)
    d = pycolmap.Database.open(db)
    by_name = {im.name: im for im in d.read_all_images()}
    for s, nm in zip(S, names):
        cam = d.read_camera(by_name[nm].camera_id); K = np.array(s["K"])
        cam.params = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]; cam.has_prior_focal_length = True; d.update_camera(cam)
    d.close(); print("features done", flush=True)

    po = pycolmap.ImportedPairingOptions(); po.match_list_path = str(sfm / "pairs.txt")
    mo = pycolmap.FeatureMatchingOptions(); mo.num_threads = 20
    pycolmap.match_image_pairs(db, matching_options=mo, pairing_options=po, device=pycolmap.Device.cpu)
    print("matching done", flush=True)

    opt = pycolmap.IncrementalPipelineOptions(); opt.num_threads = 20
    for k in ("ba_refine_focal_length", "ba_refine_principal_point", "ba_refine_extra_params"):
        if hasattr(opt, k): setattr(opt, k, False)
    opt.mapper.abs_pose_refine_focal_length = False; opt.mapper.abs_pose_refine_extra_params = False
    recs = pycolmap.incremental_mapping(db, scan, sfm / "sparse", options=opt)
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    print(rec.summary(), flush=True)

    # SfM camera→world, matched to ARKit by a similarity on the camera centres
    idx = {nm: i for i, nm in enumerate(names)}; reg = {}
    for im in rec.images.values():
        if not (im.has_pose() if callable(im.has_pose) else im.has_pose): continue
        c2w = np.eye(4); c2w[:3] = im.cam_from_world().inverse().matrix()
        reg[idx[im.name]] = c2w
    ri = sorted(reg); src = np.array([reg[i][:3, 3] for i in ri]); dst = C[ri]
    s_, R_, t_ = umeyama(src, dst)
    for _ in range(3):                                   # drop gross outliers and refit
        e = np.linalg.norm((s_ * src @ R_.T + t_) - dst, axis=1); keep = e < max(3 * np.median(e), 0.01)
        s_, R_, t_ = umeyama(src[keep], dst[keep])
    new = {}
    for i in ri:
        M = reg[i].copy(); M[:3, :3] = R_ @ M[:3, :3]; M[:3, 3] = s_ * R_ @ M[:3, 3] + t_; new[i] = M
    dc = np.array([np.linalg.norm(new[i][:3, 3] - C[i]) for i in ri])
    dr = np.array([np.degrees(np.arccos(np.clip((np.trace(new[i][:3, :3].T @ T[i][:3, :3]) - 1) / 2, -1, 1))) for i in ri])
    rep = {"images": n, "registered": len(ri), "pairs": len(pairs), "points3D": rec.num_points3D(),
           "reproj_px": round(rec.compute_mean_reprojection_error(), 3), "sim3_scale": round(float(s_), 5),
           "centre_change_cm": {"median": round(float(np.median(dc)) * 100, 2), "p90": round(float(np.percentile(dc, 90)) * 100, 2),
                                "max": round(float(dc.max()) * 100, 2)},
           "rotation_change_deg": {"median": round(float(np.median(dr)), 3), "p90": round(float(np.percentile(dr, 90)), 3),
                                   "max": round(float(dr.max()), 3)}}
    json.dump(rep, open(sfm / "report.json", "w"), indent=1); print(json.dumps(rep), flush=True)

    for f in scan.iterdir():
        if f.name not in ("samples.jsonl", "sfm"): os.symlink(f.resolve(), out / f.name)
    with open(out / "samples.jsonl", "w") as fo:
        for i, s in enumerate(S):
            s = dict(s); s["pose"] = "arkit"
            if i in new: s["T_base_link"] = new[i].tolist(); s["pose"] = "sfm"
            fo.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
