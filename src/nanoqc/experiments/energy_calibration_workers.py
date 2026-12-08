"""Assignment enumeration, worker shards, and quality filters for energy calibration."""
from __future__ import annotations

import concurrent.futures
import csv
import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from nanoqc.common.device_errors import raise_if_resource_error
from nanoqc.common.repo_io import sha256_file as sha256
from nanoqc.data.safe_graph_load import load_graph
from nanoqc.qubo.subgraph_to_qubo import read_atomistic_structure


def _manifest_graph_path(root: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Graph manifest path must be relative")
    base = root.resolve()
    path = (base / relative.replace("\\", "/")).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError(f"Graph manifest path escapes dataset or is missing: {relative}")
    return path


def assignment_components(qubo, selected: list[int]) -> tuple[float,float,float,float]:
    meta=qubo.metadata
    prior=np.asarray(meta["raw_prior_energy"],dtype=float)
    vhh=np.asarray(meta["raw_vhh_environment_energy"],dtype=float)
    antigen=np.asarray(meta["raw_antigen_energy"],dtype=float)
    pair=np.asarray(meta["raw_pair_energy_upper"],dtype=float)
    x=np.zeros(len(prior),dtype=float)
    x[selected]=1.0
    return (
        float(prior@x),
        float(vhh@x),
        float(antigen@x),
        float(x@pair@x),
    )


def chi_assignment(qubo, selected: list[int]) -> dict[str,tuple[float,...]]:
    """Recover the exact multi-chi rotamer represented by each selected QUBO bit."""
    by_variable={
        int(row["variable_index"]):row
        for row in qubo.metadata.get("rotamer_state_records",[])
    }
    result={}
    for index in selected:
        record=by_variable.get(int(index))
        if record is None:
            raise ValueError(
                f"Formal Dunbrack calibration requires complete rotamer_state_records; "
                f"missing QUBO variable {index}"
            )
        chis=tuple(float(v) for v in record.get("chi_degrees",[]))
        if not chis:
            raise ValueError(f"Missing multi-chi metadata for QUBO variable {index}")
        result[str(record["residue_id"])]=chis
    return result


def legal_assignment(groups: dict[int,tuple[int,...]], rng: np.random.Generator) -> list[int]:
    return [int(rng.choice(group)) for _,group in sorted(groups.items())]


def coarse_physical_energy(qubo, selected: list[int]) -> float:
    x=np.zeros(len(qubo.physical_self),dtype=float)
    x[selected]=1.0
    return float(qubo.physical_self@x + x@qubo.physical_pair@x)


def calibration_assignments(qubo, count: int, rng: np.random.Generator,
                            admissible=None) -> list[list[int]]:
    """Mix exact low-energy feasible states with uniform legal states.

    With ``admissible`` (A48), only states it accepts are used: the anchor is
    the lowest-energy admissible state, and the low-energy half and the
    uniform samples are drawn from the admissible states.

    The feasible space is at most 6^8 for the supported generic builder, but
    formal calibration uses six sites. To keep this stage bounded, exact
    enumeration is required only when <=100,000 configurations; otherwise the
    stage fails rather than silently changing its sampling protocol.
    """
    groups=[tuple(group) for _,group in sorted(qubo.site_to_variables.items())]
    total=1
    for group in groups:
        total*=len(group)
    if total>100000:
        raise ValueError(
            f"Calibration feasible space {total} exceeds frozen exact-enumeration cap 100000"
        )
    scored=[]
    for state in itertools.product(*groups):
        selected=[int(v) for v in state]
        scored.append((coarse_physical_energy(qubo,selected),tuple(selected)))
    scored.sort(key=lambda item:(item[0],item[1]))
    if admissible is not None:
        scored=[item for item in scored if admissible(list(item[1]))]
    if not scored:
        raise ValueError("No feasible calibration assignments")
    allowed={state for _,state in scored}

    wanted=min(int(count),len(scored))
    low_count=max(1,wanted//2)
    chosen=[list(state) for _,state in scored[:low_count]]
    seen={tuple(x) for x in chosen}
    attempts=0
    while len(chosen)<wanted and attempts<max(1000,wanted*100):
        proposal=legal_assignment(qubo.site_to_variables,rng)
        key=tuple(proposal);attempts+=1
        if key not in seen and key in allowed:
            seen.add(key);chosen.append(proposal)
    if len(chosen)<wanted:
        for _,state in scored[low_count:]:
            if state not in seen:
                seen.add(state);chosen.append(list(state))
                if len(chosen)>=wanted:
                    break
    return chosen


def is_input_quality_exclusion(exc: Exception) -> bool:
    """Recognize missing observed atoms before any calibration energy is fit."""
    from nanoqc.structure.physical_quality import StructureQualityError
    return (isinstance(exc,StructureQualityError) and exc.category.startswith("input_")) or (isinstance(exc, ValueError) and (
        str(exc).startswith("Missing heavy atoms ")
        or str(exc) == "Internal heavy-atom repair would be required"
    ))


def _calibration_shard(argv: list[str], device: str, log_path: Path) -> int:
    env=os.environ.copy()
    env["QP_OPENMM_DEVICE"]=device
    for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        env[variable]="1"
    with log_path.open("w",encoding="utf-8") as log:
        return subprocess.run([sys.executable,"-m",
            "nanoqc.experiments.generate_energy_calibration_dataset",*argv],
            env=env,stdout=log,stderr=subprocess.STDOUT,check=False).returncode


def _run_parallel_shards(args: argparse.Namespace) -> int:
    """Evaluate disjoint training complexes on declared GPUs; merge in input order."""
    args.out_csv.parent.mkdir(parents=True,exist_ok=True)
    provenance_path=args.out_provenance or args.out_csv.with_suffix(".provenance.json")
    with tempfile.TemporaryDirectory(prefix="calibration_shards_",dir=args.out_csv.parent) as scratch:
        root=Path(scratch)
        jobs=[]
        for index in range(args.workers):
            device=args.gpu_devices[index % len(args.gpu_devices)]
            csv_path=root/f"shard_{index}.csv"
            prov_path=root/f"shard_{index}.json"
            log_path=root/f"shard_{index}.log"
            if getattr(args,"dual_energy_diagnostic",False):
                log_path=args.out_csv.parent/"worker_logs"/f"gpu_{device}_shard_{index}.log"
                log_path.parent.mkdir(parents=True,exist_ok=True)
            child=[*sys.argv[1:],"--workers","1","--shard-count",str(args.workers),
                "--shard-index",str(index),"--out-csv",str(csv_path),
                "--out-provenance",str(prov_path)]
            jobs.append((child,device,csv_path,prov_path,log_path))
        from nanoqc.experiments import generate_energy_calibration_dataset as _cal
        shard_fn = _cal._calibration_shard
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(shard_fn,child,device,log)
                for child,device,_,_,log in jobs]
            codes=[future.result() for future in futures]
        if any(codes):
            detail="; ".join(f"shard {i} exit={code}: {jobs[i][4].read_text(encoding='utf-8')[-2000:]}"
                for i,code in enumerate(codes) if code)
            error=RuntimeError("Calibration shard failed: "+detail)
            raise_if_resource_error(error, stage_hint="calibration shards",
                                    record_path=args.out_csv.parent/"device_resource_failure.json")
            raise error
        chunks=[];provenances=[];fieldnames=None
        for _,_,csv_path,prov_path,_ in jobs:
            with csv_path.open(newline="",encoding="utf-8") as handle:
                reader=csv.DictReader(handle)
                if fieldnames is None: fieldnames=reader.fieldnames
                elif fieldnames!=reader.fieldnames: raise ValueError("Calibration shard schema mismatch")
                chunks.extend(reader)
            provenances.append(json.loads(prov_path.read_text(encoding="utf-8")))
        for key in ("source_manifest_sha256","cluster_map_sha256","checkpoint_sha256",
                    "rotamer_mode","seed_policy","diagnostic_mode","diagnostic_iterations",
                    "solvent_model","active_sites","assignments_per_complex"):
            if any(part.get(key)!=provenances[0].get(key) for part in provenances[1:]):
                raise ValueError(f"Calibration shards disagree on {key}")
        chunks.sort(key=lambda row:(int(row["training_row_index"]),int(row["assignment_index"])))
        succeeded={int(row["training_row_index"]) for row in chunks}
        excluded={int(record["training_row_index"]) for part in provenances
                  for record in part["input_quality_exclusions"]}
        failed={int(record["training_row_index"]) for part in provenances
                for record in part["failures"]}
        expected=set(range(sum(int(part["complexes_discovered"]) for part in provenances)))
        if (succeeded & excluded or succeeded & failed or excluded & failed
                or succeeded | excluded | failed != expected):
            raise ValueError("Calibration shards do not close the training manifest denominator")
        temp_csv=args.out_csv.with_suffix(args.out_csv.suffix+".tmp")
        with temp_csv.open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=fieldnames)
            writer.writeheader();writer.writerows(chunks)
        temp_csv.replace(args.out_csv)
        provenance=provenances[0]
        for key in ("complexes_discovered","complexes_attempted","complexes_succeeded",
                    "rows_written"):
            provenance[key]=sum(int(part[key]) for part in provenances)
        for key in ("failures","input_quality_exclusions"):
            provenance[key]=sorted((record for part in provenances for record in part[key]),
                key=lambda record:int(record["training_row_index"]))
        discovered=provenance["complexes_discovered"]
        attempted=provenance["complexes_attempted"]
        provenance["input_quality_exclusion_fraction"]=(
            len(provenance["input_quality_exclusions"])/discovered if discovered else 0.0)
        provenance["generation_failure_fraction"]=(
            len(provenance["failures"])/attempted if attempted else 1.0)
        provenance.update(parallel_workers=args.workers,gpu_devices=args.gpu_devices,
            workers_per_gpu_limit=getattr(args,"workers_per_gpu",1),
            worker_gpu_assignment=[job[1] for job in jobs],
            worker_compute_threads=1,
            shard_count=args.workers,seed_policy="per_training_manifest_row_seedsequence",
            csv_sha256=sha256(args.out_csv))
        provenance_path.write_text(json.dumps(provenance,indent=2,sort_keys=True)+"\n",encoding="utf-8")
        if not chunks and not args.dual_energy_diagnostic: raise RuntimeError("No calibration rows generated")
    print(args.out_csv)
    return 0
