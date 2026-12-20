"""Decision tests with the same event and API shapes as the base checker."""
import itertools
import json
import os
import unittest
from unittest.mock import patch

import review

HEAD = "a" * 40
APPROVE = f"QLM-ARCH APPROVE {HEAD}"
BLOCK = f"QLM-ARCH BLOCK {HEAD}"


IDS = itertools.count()


def comment(body, user=1):
    return {"id": next(IDS), "created_at": "2026-12-19T10:00:00Z",
            "updated_at": "2026-12-19T10:00:00Z", "body": body, "user": {"id": user}}


class Decisions(unittest.TestCase):
    def check(self, comments=(), reviews=(), author=1, kind="User"):
        event = {
            "repository": {"owner": {"id": 1, "login": "owner", "type": kind}},
            "pull_request": {"number": 5, "user": {"id": author, "login": "writer"},
                             "head": {"sha": HEAD}},
        }
        def response(args):
            url = args[-1]
            rows = comments if url.endswith("/comments") else reviews
            return json.dumps([[row] for row in rows])

        with patch.dict(os.environ, GITHUB_EVENT_PATH="event", GITHUB_REPOSITORY="owner/repo"), \
                patch.object(review.Path, "read_text", return_value=json.dumps(event)), \
                patch.object(review.subprocess, "check_output", side_effect=response):
            review.check_approval()

    def test_one_owner_decision_and_withdrawal(self):
        self.check([comment(APPROVE)])
        self.check([comment(BLOCK), comment(APPROVE)])
        with self.assertRaises(SystemExit):
            self.check([comment(APPROVE), comment(BLOCK)])

    def test_order_and_edits_across_pages(self):
        early, late = comment(APPROVE), comment(BLOCK)
        with self.assertRaises(SystemExit):
            self.check([late, early])
        later = "2026-12-19T10:00:01Z"
        self.check([dict(early, created_at=later, updated_at=later), late])
        with self.assertRaises(SystemExit):
            self.check([dict(early, updated_at=later)])
        self.check([early, dict(late, updated_at=later)])

    def test_no_implicit_or_stale_authority(self):
        for rows in [[], [comment(APPROVE, 2)], [comment(APPROVE[:-1])],
                     [comment("> " + APPROVE)], [comment(APPROVE + "\nchanges requested")],
                     [comment(APPROVE.replace(HEAD, "b" * 40))]]:
            with self.assertRaises(SystemExit):
                self.check(rows)
        with self.assertRaises(SystemExit):
            self.check([comment(APPROVE)], kind="Organization")
        with self.assertRaises(SystemExit):
            self.check([comment(APPROVE)], author=2)

    def test_formal_review_still_works(self):
        ok = dict(user={"login": "member"}, author_association="MEMBER",
                  commit_id=HEAD, body="QLM-ARCH", state="APPROVED")
        self.check(reviews=[ok], author=2)
        with self.assertRaises(SystemExit):
            self.check([comment(BLOCK)], [ok])
        with self.assertRaises(SystemExit):
            self.check(reviews=[ok, dict(ok, state="CHANGES_REQUESTED")])
        with self.assertRaises(SystemExit):
            self.check(reviews=[dict(ok, user={"login": "writer"})])
