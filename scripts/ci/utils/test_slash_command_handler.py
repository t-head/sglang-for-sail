# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import Mock

from scripts.ci.utils import slash_command_handler as handler


class TestGenericRetry(unittest.TestCase):
    def test_pr_author_can_retry_lint_but_never_ppu(self):
        repo = Mock(full_name="t-head/sglang-for-sail")
        pr = Mock(draft=False)
        pr.get_files.return_value = []
        pr.get_labels.return_value = []
        runs = []
        for index, path in enumerate(
            (
                "lint.yml",
                "pr-test-ppu.yml@refs/heads/sail_ci_cd",
                "nightly-test-ppu.yml",
            )
        ):
            run = Mock(
                id=index,
                workflow_id=index,
                path=f".github/workflows/{path}",
                event="pull_request_target",
                head_branch=pr.head.ref,
                head_repository=pr.head.repo,
                status="completed",
                conclusion="failure",
            )
            run.jobs.return_value = []
            runs.append(run)
        repo.get_workflow_runs.return_value = runs

        handler.handle_rerun_failed_ci(repo, pr, Mock(), {"can_rerun_failed_ci": True})

        runs[0].rerun_failed_jobs.assert_called_once()
        for run in runs[1:]:
            run.rerun.assert_not_called()
            run.rerun_failed_jobs.assert_not_called()
