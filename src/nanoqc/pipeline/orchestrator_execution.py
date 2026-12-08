"""Subprocess execution, upstream validation, and stage execution mixin for Orchestrator."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from nanoqc.common.cpu_runtime import CPUStageMonitor
from nanoqc.common.gpu_runtime import GPUStageMonitor
from nanoqc.common.repo_io import sha256_file as sha256_of
from nanoqc.pipeline.orchestrator_common import (
    PREREQUISITE_BLOCK_PREFIX,
    STAGE_PREREQUISITES,
    StageResult,
    atomic_write_json,
    resolve_path,
    subprocess_environment,
    utc_timestamp,
)
from nanoqc.pipeline.stage_contracts import StageContractsMixin


class OrchestratorExecutionMixin:
    """Subprocess runner, stage lifecycle, and artifact verification methods."""

    def _run_subprocess(self, stage: str, argv: Sequence[str], *, cwd: Optional[Path] = None,
                         env: Optional[Dict[str, str]] = None) -> tuple[int, Path]:
        log_path = self.log_dir / f"{stage}.log"
        started = utc_timestamp()
        hardware = self.config.get("hardware", {})
        full_env = subprocess_environment(hardware, Path(self.repo_root))
        if env:
            full_env.update(env)
        timeout_seconds=float(self.config.get("control",{}).get("stage_timeout_seconds",0) or 0)
        timeout=timeout_seconds if timeout_seconds>0 else None
        with log_path.open("a", encoding="utf-8") as log_handle, GPUStageMonitor(
                log_path.with_suffix(".gpu.csv"),enabled=hardware.get("gpu_monitor_enabled",False),
                interval=hardware.get("gpu_monitor_interval_seconds",10)), CPUStageMonitor(
                log_path.with_suffix(".cpu.csv"),enabled=hardware.get("cpu_monitor_enabled",False),
                interval=hardware.get("cpu_monitor_interval_seconds",10)) as cpu_monitor:
            log_handle.write(f"\n=== {started} :: {' '.join(argv)} ===\n")
            log_handle.flush()
            use_process_group=os.name=="posix"
            process=subprocess.Popen(
                argv,cwd=str(cwd or self.repo_root),env=full_env,
                stdout=log_handle,stderr=subprocess.STDOUT,
                start_new_session=use_process_group,
            )
            cpu_monitor.watch(process.pid)
            try:
                return process.wait(timeout=timeout),log_path
            except subprocess.TimeoutExpired:
                if use_process_group:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL); process.wait()
                else:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
                log_handle.write(
                    f"\n[orchestrator] stage timeout after {timeout_seconds:.3f} seconds; "
                    "subprocess process group terminated.\n")
                log_handle.flush()
                return 124,log_path

    def _stage_result_roots(self, stage: str) -> list[Path]:
        mapping={
            "env_check":[self.run_dir/"env_check.json"],
            "smoke_check":[self.run_dir/"smoke_check"],
            "data_audit":[self.run_dir/"audit"],
            "queue_freeze":[
                self.dataset_dir(),self.run_dir/"validation_queue"/"freeze",
                self.run_dir/"independence",
            ],
            "egnn_train":[self.checkpoint_dir()],
            "energy_calibration":[self.run_dir/"calibration"],
            "method_sensitivity":[self.run_dir/"method_sensitivity"],
            "qc_benchmark":[self.run_dir/"qc_benchmark"],
            "quantum_exploration":[self.run_dir/"quantum_exploration"],
            "structure_experiment":[
                self.run_dir/"dev_queue",self.run_dir/"validation_queue",
                *sorted(self.run_dir.glob("dev_queue_solvent_*")),
            ],
            "external_validation":[self.run_dir/"external_validation"],
            "statistics":[self.run_dir/"statistics"],
            "final_report":[self.run_dir/(self.config.get("final_report",{}) or {}).get(
                "filename","FINAL_RESEARCH_REPORT.md")],
        }
        return mapping.get(stage,[])

    def _upstream_fingerprints(self, prerequisites: Sequence[str]) -> Dict[str, Optional[str]]:
        """Content fingerprint of each prerequisite's recorded results (None when absent).

        Hashes the status and the (path, size, sha256) artifact list of the
        prerequisite's results manifest, not its timestamp, so a bit-identical
        re-run does not invalidate downstream results but any changed artifact does.
        """
        fingerprints: Dict[str, Optional[str]] = {}
        for prereq in prerequisites:
            path=self.results_manifest_dir/f"{prereq}.json"
            try:
                manifest=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            except (OSError,json.JSONDecodeError):
                manifest={"unreadable":True}
            if not isinstance(manifest,dict):
                fingerprints[prereq]=None
                continue
            content=json.dumps({"status":manifest.get("status"),
                                "artifacts":manifest.get("artifacts")},sort_keys=True)
            fingerprints[prereq]=hashlib.sha256(content.encode("utf-8")).hexdigest()
        return fingerprints

    def _validate_upstream_chain_fresh(
        self, stage: str, _seen: Optional[set] = None
    ) -> tuple[bool, str]:
        """Recursively confirm every ancestor of ``stage`` is still fresh.

        ``run_stage``'s existing resume check only compares ``stage``'s own
        direct prerequisites' fingerprints against what was recorded when
        ``stage`` completed -- a re-run of a stage TWO OR MORE hops upstream
        (e.g. data_audit re-run, invalidating queue_freeze's inputs, without
        queue_freeze itself being re-run) would leave queue_freeze's own
        recorded fingerprint of data_audit unchanged only if queue_freeze
        also re-ran; if it did not, queue_freeze's manifest is now stale but
        the direct one-hop check on egnn_train (whose only recorded
        prerequisite is queue_freeze) would not catch it. This walks the
        full ancestor chain via STAGE_PREREQUISITES instead.

        Returns ``(True, "")`` for a stage name not present in
        STAGE_PREREQUISITES (nothing to check) or with no completed manifest
        yet (nothing to compare against -- run_stage's own prerequisite loop
        already enforces the prerequisite has completed before this runs).
        """
        seen = _seen if _seen is not None else set()
        if stage in seen:
            return True, ""
        seen.add(stage)
        if stage not in STAGE_PREREQUISITES:
            return True, ""
        manifest_path = self.results_manifest_dir / f"{stage}.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
        except (OSError, json.JSONDecodeError):
            manifest = None
        if not isinstance(manifest, dict):
            return True, ""
        recorded_upstream = manifest.get("upstream_results_manifest_sha256") or {}
        prereqs = STAGE_PREREQUISITES[stage]
        current_upstream = self._upstream_fingerprints(prereqs)
        if recorded_upstream != current_upstream:
            changed = sorted(
                name for name in set(current_upstream) | set(recorded_upstream)
                if recorded_upstream.get(name) != current_upstream.get(name))
            return False, f"stage '{stage}' upstream changed: {', '.join(changed) or 'unrecorded upstream binding'}"
        for prereq in prereqs:
            ok, detail = self._validate_upstream_chain_fresh(prereq, seen)
            if not ok:
                return False, detail
        return True, ""

    def _write_stage_results_manifest(self, stage: str, result: StageResult,
                                      validation_detail: str,
                                      upstream: Optional[Dict[str, Optional[str]]] = None) -> Path:
        files=[]
        seen=set()
        for root in self._stage_result_roots(stage):
            candidates=[root] if root.is_file() else (list(root.rglob("*")) if root.is_dir() else [])
            for file in candidates:
                if not file.is_file():
                    continue
                try:
                    rel=str(file.relative_to(self.run_dir))
                except ValueError:
                    rel=str(file.resolve())
                if rel in seen:
                    continue
                seen.add(rel)
                size=file.stat().st_size
                row={"path":rel,"size_bytes":size}
                if size<=64*1024*1024:
                    try: row["sha256"]=sha256_of(file)
                    except OSError: row["sha256"]=None
                files.append(row)
        path=self.results_manifest_dir/f"{stage}.json"
        atomic_write_json(path,{
            "stage":stage,
            "status":result.status,
            "generated_utc":utc_timestamp(),
            "validation_detail":validation_detail,
            # Binds this stage's results to the exact upstream results it
            # consumed; a resumed run rejects them if an upstream stage has
            # been re-run since (see run_stage).
            "upstream_results_manifest_sha256":dict(upstream or {}),
            "artifact_count":len(files),
            "artifacts":sorted(files,key=lambda x:x["path"]),
        })
        return path

    # -- generic stage runner ----------------------------------------------
    def run_stage(self, stage: str, prerequisites: Sequence[str],
                  fn: Callable[[], StageResult]) -> StageResult:
        if self.only is not None and stage != self.only:
            existing = self._load_stage_status(stage)
            if existing and existing["status"] in ("completed", "completed_with_failures"):
                return StageResult(stage, "skipped", utc_timestamp(), utc_timestamp(),
                                    None, "Skipped (--only targets a different stage; already completed).")
            return StageResult(stage, "skipped", utc_timestamp(), utc_timestamp(),
                                None, "Skipped (--only targets a different stage; not yet run).")
        if not self.config.get("stages", {}).get(stage, True):
            # Persist an auditable skipped marker. A disabled stage is NOT
            # generally equivalent to completion: only smoke_check is an
            # explicitly optional prerequisite. Scientific dependencies
            # remain fail-closed and cannot be bypassed with a stage toggle.
            result = StageResult(stage, "skipped", utc_timestamp(), utc_timestamp(),
                                  None, "Skipped (disabled in full_experiment_config.yaml).")
            self._save_stage_status(result)
            return result
        for prereq in prerequisites:
            record = self._load_stage_status(prereq)
            optional_skip = bool(
                prereq=="smoke_check" and record and record["status"]=="skipped"
            )
            if not record or (record["status"] not in ("completed", "completed_with_failures") and not optional_skip):
                result = StageResult(stage, "failed", utc_timestamp(), utc_timestamp(), None,
                                      f"Prerequisite stage '{prereq}' has not completed; refusing to start.")
                self._save_stage_status(result)
                return result
            if not optional_skip:
                prereq_ok,prereq_detail=self._validate_completed_stage_artifacts(prereq)
                if not prereq_ok:
                    result=StageResult(
                        stage,"failed",utc_timestamp(),utc_timestamp(),1,
                        f"Prerequisite stage '{prereq}' has a completed marker but failed artifact "
                        f"verification: {prereq_detail}")
                    self._save_stage_status(result)
                    return result
                chain_ok,chain_detail=self._validate_upstream_chain_fresh(prereq)
                if not chain_ok:
                    result=StageResult(
                        stage,"failed",utc_timestamp(),utc_timestamp(),1,
                        f"Prerequisite stage '{prereq}' has a completed marker and intact artifacts, "
                        f"but its upstream chain is stale: {chain_detail}")
                    self._save_stage_status(result)
                    return result
        existing = self._load_stage_status(stage)
        if existing and stage not in self.force_restage:
            if existing["status"] in ("completed", "completed_with_failures"):
                resume_ok,resume_detail=self._validate_completed_stage_artifacts(stage)
                if not resume_ok:
                    result=StageResult(
                        stage,"failed",existing["started_utc"],utc_timestamp(),1,
                        "Resume integrity check failed: "+resume_detail+
                        f" Use --force-restage {stage} after investigating.",
                        existing.get("argv",[]),existing.get("log_path"),False)
                    self._save_stage_status(result)
                    return result
                try:
                    recorded=json.loads((self.results_manifest_dir/f"{stage}.json").read_text(encoding="utf-8"))
                except (OSError,json.JSONDecodeError):
                    recorded=None
                recorded_upstream=(recorded or {}).get("upstream_results_manifest_sha256") if isinstance(recorded,dict) else None
                current_upstream=self._upstream_fingerprints(prerequisites)
                if recorded_upstream!=current_upstream:
                    changed=sorted(
                        name for name in set(current_upstream)|set(recorded_upstream or {})
                        if (recorded_upstream or {}).get(name)!=current_upstream.get(name))
                    result=StageResult(
                        stage,"failed",existing["started_utc"],utc_timestamp(),1,
                        "Resume integrity check failed: upstream stage results changed since this "
                        f"stage completed ({', '.join(changed) or 'unrecorded upstream binding'}). "
                        f"Its results were built on superseded inputs; use --force-restage {stage} "
                        "(with a fresh output) or start a new run.",
                        existing.get("argv",[]),existing.get("log_path"),False)
                    self._save_stage_status(result)
                    return result
                print(f"[{stage}] Already {existing['status']}; verified artifacts and skipping "
                      f"(use --force-restage {stage} to redo).")
                return StageResult(stage, existing["status"], existing["started_utc"],
                                    existing["finished_utc"], existing["returncode"],
                                    "Resumed with artifact verification: "+resume_detail,
                                    existing.get("argv", []), existing.get("log_path"), True)
            if existing["status"] == "failed" and str(existing.get("detail","")).startswith(
                    PREREQUISITE_BLOCK_PREFIX):
                # Refused earlier only because a prerequisite was incomplete; the
                # stage never ran. Prerequisites are verified above, so run it now.
                print(f"[{stage}] Previously blocked by a prerequisite; prerequisites now verified, running.")
            elif existing["status"] == "failed":
                print(f"[{stage}] Previously FAILED systemically: {existing['detail']}")
                print(f"[{stage}] Not auto-retrying. Pass --force-restage {stage} to retry after investigating.")
                return StageResult(stage, "failed", existing["started_utc"], utc_timestamp(),
                                    existing["returncode"], "Not retried: " + existing["detail"])
        print(f"[{stage}] Starting.")
        running=StageResult(
            stage,"running",utc_timestamp(),utc_timestamp(),None,
            "Stage started; terminal status not yet recorded.")
        self._save_stage_status(running)
        try:
            result = fn()
        except Exception:
            result = StageResult(stage, "failed", utc_timestamp(), utc_timestamp(), None,
                                  "Unhandled exception in orchestrator stage function:\n" + traceback.format_exc())
        validation_detail="stage did not claim completion"
        if result.status in ("completed","completed_with_failures"):
            artifacts_ok,validation_detail=self._validate_completed_stage_artifacts(
                stage,require_results_manifest=False)
            if not artifacts_ok:
                result=StageResult(
                    stage,"failed",result.started_utc,utc_timestamp(),1,
                    "Stage returned completion but required experimental results failed validation: "
                    +validation_detail,
                    result.argv,result.log_path,False,
                )
        self._write_stage_results_manifest(
            stage,result,validation_detail,upstream=self._upstream_fingerprints(prerequisites))
        self._save_stage_status(result)
        print(f"[{stage}] {result.status}: {result.detail}")
        return result

    # -- artifact acceptance -------------------------------------------------
    @staticmethod
    def _artifacts_present(paths: Sequence[Path]) -> tuple[bool, str]:
        missing = [str(p) for p in paths if not p.is_file() or p.stat().st_size == 0]
        if missing:
            return False, "Missing or empty expected artifact(s): " + ", ".join(missing)
        return True, "All expected artifacts present and non-empty."

    def _validate_completed_stage_artifacts(
        self, stage: str, *, require_results_manifest: bool = True
    ) -> tuple[bool, str]:
        """Revalidate critical experimental results before trusting completion."""
        def require(paths: Sequence[Path]) -> tuple[bool, str]:
            return self._artifacts_present(paths)

        def read_json(path: Path) -> tuple[Optional[dict], Optional[str]]:
            try:
                value=json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                return None,f"Unreadable JSON {path}: {type(exc).__name__}: {exc}"
            if not isinstance(value,dict):
                return None,f"Expected JSON object at {path}"
            return value,None

        if require_results_manifest and stage!="smoke_check":
            manifest_path=self.results_manifest_dir/f"{stage}.json"
            ok,detail=require([manifest_path])
            if not ok:
                return False,"Missing stage results manifest: "+detail
            manifest,error=read_json(manifest_path)
            if error:return False,error
            if manifest.get("stage")!=stage or manifest.get("status") not in ("completed","completed_with_failures"):
                return False,f"Invalid results manifest status for {stage}: {manifest.get('status')}"
            artifacts=manifest.get("artifacts")
            if (not isinstance(artifacts,list) or not artifacts
                    or manifest.get("artifact_count")!=len(artifacts)):
                return False,f"Invalid or empty results manifest artifact list for {stage}"
            seen_paths=set()
            run_root=self.run_dir.resolve()
            for entry in artifacts:
                if not isinstance(entry,dict) or not isinstance(entry.get("path"),str):
                    return False,f"Malformed results manifest artifact for {stage}"
                rel=Path(entry["path"])
                if rel.is_absolute() or entry["path"] in seen_paths:
                    return False,f"Unsafe or duplicate results manifest path for {stage}: {rel}"
                seen_paths.add(entry["path"])
                path=(run_root/rel).resolve()
                if not path.is_relative_to(run_root) or not path.is_file():
                    return False,f"Results manifest artifact missing/outside run: {rel}"
                expected_size=entry.get("size_bytes")
                if type(expected_size) is not int or path.stat().st_size!=expected_size:
                    return False,f"Results manifest artifact size mismatch: {rel}"
                expected_sha=entry.get("sha256")
                if expected_sha is not None:
                    if not isinstance(expected_sha,str) or sha256_of(path)!=expected_sha:
                        return False,f"Results manifest artifact sha256 mismatch: {rel}"
                elif expected_size<=64*1024*1024:
                    return False,f"Results manifest lacks sha256 for small artifact: {rel}"

        # Called through the class, not ``self``: the results contract is a fixed
        # acceptance table that a subclass must not be able to override or weaken.
        return StageContractsMixin._validate_stage_contract(self, stage, require, read_json)
