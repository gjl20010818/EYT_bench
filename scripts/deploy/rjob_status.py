#!/usr/bin/env python3
"""Query rjob status in shai-core (where the gemma-4 vllm jobs live).

The default `rjob` CLI lists from $KUBEBRAIN_NAMESPACE=shai-data; our jobs are
in shai-core (via --namespace=shai-core on submit). Use this helper instead.

Usage:
    python3 rjob_status.py                                # list eyt-vllm-* jobs
    python3 rjob_status.py eyt-vllm-gemma-4-31b-think     # one job, full info
"""
import os
import sys
import json

os.environ['KUBEBRAIN_NAMESPACE'] = 'shai-core'
from brainpp.rjob import client as cli_mod  # noqa: E402

c = cli_mod.RJobClient(
    cluster_entry='',
    namespace='shai-core',
    access_key=os.environ.get('BRAINPP_ACCESS_KEY_ID', ''),
    secret_key=os.environ.get('BRAINPP_SECRET_ACCESS_KEY', ''),
)

names = sys.argv[1:] or None
jobs = c.list(job_names=names)
if names is None:
    jobs = [j for j in jobs if j.metadata.name.startswith('eyt-vllm-')]

print(f"namespace=shai-core  count={len(jobs)}")
for j in jobs:
    name = j.metadata.name
    status = j.status.current.name
    print(f"\n=== {name}  status={status} ===")
    if j.spec.tasks:
        for tname, task in j.spec.tasks.items():
            for rs in task.replicaStatus:
                print(f"  replica#{rs.process_id} state={rs.state.name} "
                      f"ip={rs.ip} node_ip={rs.node_ip} node={rs.node_name}")
