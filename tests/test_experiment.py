from pathlib import Path
import cv2
import numpy as np
import pytest
from experiment import (generate, match_pair, evaluate_ground_truth, run,
                        save_image, write_csv, FIELDS, load_image, METHODS)

@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(13)
    image = rng.integers(0,256,(400,500,3),dtype=np.uint8)
    for _ in range(65):
        x,y = int(rng.integers(20,480)),int(rng.integers(20,380))
        cv2.circle(image,(x,y),int(rng.integers(5,22)),
                   tuple(map(int,rng.integers(0,256,3))),2)
    cv2.putText(image,"VISION LAB 03",(35,210),cv2.FONT_HERSHEY_SIMPLEX,
                1.3,(0,0,0),4)
    ref = tmp_path/"reference.png"
    save_image(ref,image)
    return generate(ref,tmp_path/"synthetic","fixture")

@pytest.mark.parametrize("method",METHODS)
def test_positive(dataset,method):
    import json
    case=next(r for r in dataset if r["factor"]=="brightness" and r["level"]==1)
    obj,scene=load_image(case["reference"]),load_image(case["scene"])
    r,_=match_pair(obj,scene,method)
    evaluate_ground_truth(r,json.loads(case["gt_corners"]),scene)
    assert r["status"]=="detected",r
    assert r["gt_pass"],r
    assert np.asarray(r["homography"]).shape==(3,3)
    assert np.asarray(r["predicted_corners"]).shape==(4,2)

@pytest.mark.parametrize("method",METHODS)
def test_blank(dataset,method):
    case=next(r for r in dataset if r["case_id"]=="fixture_blank")
    r,_=match_pair(load_image(case["reference"]),load_image(case["scene"]),method)
    assert r["status"]=="not_detected"
    assert r["corner_px"] is None

def test_batch(dataset,tmp_path):
    selected=[next(r for r in dataset if r["factor"]=="brightness" and r["level"]==1),
              next(r for r in dataset if r["case_id"]=="fixture_blank")]
    missing=dict(selected[0],case_id="missing",scene=str(tmp_path/"missing.png"))
    manifest=tmp_path/"cases.csv"
    write_csv(manifest,selected+[missing],FIELDS)
    out=tmp_path/"outputs"
    results=run([manifest],out,repeats=1)
    assert len(results)==6
    assert sum(r["status"]=="error" for r in results)==2
    assert (out/"summary.csv").exists()
    assert (out/"runs.csv").exists()
    assert (out/"cases"/selected[0]["case_id"]/"SIFT"/"05_detection.png").exists()
    with pytest.raises(ValueError):
        run([manifest],out,repeats=1)
