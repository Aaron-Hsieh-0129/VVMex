#!/usr/bin/env python3
"""Exercise backend selection and owner approval without credentials or GitHub writes."""
import json
from pathlib import Path
import subprocess
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
BACKENDS = {"cpu": "VVMEX_RUNNER", "gpu": "VVMEX_GPU_RUNNER"}

# These job conditions use only boolean operators, string comparisons and
# startsWith. Exercise both actual predicates with synthetic event payloads.
HARNESS = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const {condition, github, vars} = JSON.parse(fs.readFileSync(0, 'utf8'));
const startsWith = (value, prefix) => value.toLowerCase().startsWith(prefix.toLowerCase());
const result = vm.runInNewContext(condition, {github, vars, startsWith}, {timeout: 1000});
process.stdout.write(JSON.stringify(result));
"""


def workflow_for(backend):
    return yaml.safe_load((ROOT / f".github/workflows/{backend}-tests.yml").read_text())


class ApprovalTests(unittest.TestCase):
    def assert_policy(self, expected, *, event="pull_request", setting="true",
                      author="contributor", actor="contributor", ref="refs/heads/topic",
                      head="owner/project", rerun_by="owner"):
        payload = {}
        if event == "pull_request":
            payload["pull_request"] = {"user": {"login": author},
                                       "head": {"repo": {"full_name": head}}}
        github = dict(event_name=event, event=payload, actor=actor, ref=ref,
                      repository="owner/project", triggering_actor=rerun_by)
        for backend, switch in BACKENDS.items():
            with self.subTest(backend=backend, event=event, setting=setting, head=head):
                # Set the other switch to the opposite value to detect cross-wiring.
                variables = {name: "false" if setting == "true" else "true"
                             for name in BACKENDS.values()}
                variables[switch] = setting
                condition = workflow_for(backend)["jobs"][backend]["if"]
                data = dict(condition=condition, github=github, vars=variables)
                result = subprocess.run(["node", "-e", HARNESS], input=json.dumps(data),
                                        capture_output=True, text=True, check=True)
                self.assertIs(json.loads(result.stdout), expected)

    def test_dependabot_pr_skips_model_tests_even_when_owner_reruns_it(self):
        for actor in ["dependabot[bot]", "owner"]:
            self.assert_policy(False, author="dependabot[bot]", rerun_by=actor)

    def test_dependabot_pushes_skip_model_tests(self):
        self.assert_policy(False, event="push", actor="dependabot[bot]")
        self.assert_policy(False, event="push", ref="refs/heads/dependabot/pip/python")

    def test_manual_dispatch_can_request_a_dependabot_branch(self):
        self.assert_policy(True, event="workflow_dispatch", ref="refs/heads/dependabot/pip/python")

    def test_enabled_backends_request_review_on_every_trigger(self):
        for event in ["push", "pull_request", "workflow_dispatch"]:
            for actor in ["owner", "administrator", "contributor"]:
                self.assert_policy(True, event=event, actor=actor, author=actor)

    def test_explicit_disabled_setting_never_launches_a_runner(self):
        for setting in ["false", "FALSE", "invalid"]:
            for head in ["owner/project", "fork/project"]:
                self.assert_policy(False, setting=setting, head=head)

    def test_missing_setting_only_allows_fork_review_requests(self):
        for event in ["pull_request", "push", "workflow_dispatch"]:
            self.assert_policy(False, event=event, setting="")
        self.assert_policy(False, setting="", head="")
        self.assert_policy(True, setting="", head="fork/project")
        self.assert_policy(False, setting="", head="fork/project", author="dependabot[bot]")

    def test_direct_self_hosted_jobs_always_require_owner_review(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                workflow = workflow_for(backend)
                self.assertEqual(set(workflow["jobs"]), {backend})
                job = workflow["jobs"][backend]
                self.assertNotIn("needs", job)
                self.assertEqual(job["runs-on"], ["self-hosted", f"vvmex-{backend}"])
                self.assertEqual(job["environment"], {"name": "ci-self-hosted"})
                self.assertEqual(workflow["permissions"], {"contents": "read"})
                self.assertNotIn("admin_actor", str(workflow))
                self.assertNotIn("ci-self-hosted-admin", str(workflow))
                events = workflow.get("on", workflow.get(True))
                self.assertEqual(set(events), {"pull_request", "push", "workflow_dispatch"})

    def test_basic_checks_stay_on_github_hosted_runners_without_heavy_approval(self):
        checks = yaml.safe_load((ROOT / ".github/workflows/checks.yml").read_text())
        events = checks.get("on", checks.get(True))
        self.assertIn("pull_request", events)
        for job in checks["jobs"].values():
            self.assertEqual(job["runs-on"], "ubuntu-latest")
            self.assertNotIn("environment", job)
        self.assertEqual(checks["permissions"], {"contents": "read"})

    def test_only_scheduled_or_manual_nightly_jobs_can_omit_owner_review(self):
        for path in (ROOT / ".github/workflows").glob("*.yml"):
            workflow = yaml.safe_load(path.read_text())
            for job in workflow["jobs"].values():
                runners = job.get("runs-on", [])
                if "self-hosted" not in runners:
                    continue
                if path.name == "nightly.yml":
                    events = workflow.get("on", workflow.get(True))
                    self.assertEqual(set(events), {"schedule", "workflow_dispatch"})
                else:
                    self.assertEqual(job.get("environment"), {"name": "ci-self-hosted"}, path.name)

    def test_both_backends_keep_cleo_and_multirank_coverage(self):
        for backend in BACKENDS:
            workflow = workflow_for(backend)
            configure = next(step["run"] for step in workflow["jobs"][backend]["steps"]
                             if step.get("name") == "Configure")
            self.assertIn("-DVVM_TEST_CLEO=ON", configure)
            self.assertIn("-DVVM_TEST_MULTIRANK=ON", configure)


if __name__ == "__main__":
    unittest.main()
