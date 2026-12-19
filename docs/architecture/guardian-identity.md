# Independent guardian identity proposal

Decision requested from the repository owner. Keep the current approval check unchanged.
The repository has a personal owner. At the 19 December audit the sole listed collaborator
was also the PR author. Separate sessions using that login cannot approve each other.

## Immediate route for #242

Choose an independent reviewer with their own GitHub account. The owner invites the reviewer
as a collaborator on this repository alone. Accept the invitation before reviewing. A personal
repository gives collaborators [write access](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/permission-levels-for-a-personal-account-repository).
Grant no administration or bypass rights. Protect main and the check definitions. Use the web
review UI without issuing a token. The implementer must never operate the reviewer's account.

1. Check the base, head SHA, complete diff, tests, register and changed workflow against the
   constitution. Recuse anyone who contributed implementation. Record the evidence and unresolved
   conditions. Delivery remains responsible for model qualification.
2. If satisfied, the reviewer submits a formal approving review on that exact head with
   `QLM-ARCH` on its own line. A comment or approval on an earlier revision is insufficient.
3. A maintainer reruns the guardian job. Confirm the accepted login, head, eligible association
   and current decision in the workflow. Repeat review after any head change. Keep the PR open
   on missing, stale, dismissed or superseded approval.

## Optional automation

An installation token alone does not establish an eligible reviewer association. Prefer a
guardian-operated GitHub App with a user access token for the independent collaborator.
Install only on this repository. Request metadata read, [pull requests write](https://docs.github.com/en/rest/pulls/reviews#create-a-review-for-a-pull-request)
for formal reviews, and [contents read](https://docs.github.com/en/rest/repos/contents#get-repository-content)
if the reviewer service reads source. No contents write, actions write, checks write, secrets,
workflows or administration permissions. A maintainer can rerun checks separately.

Keep credentials and the review decision outside implementation sessions and PR jobs. Review
untrusted code in isolation without credentials. Submit only after independent sign-off,
specifying the reviewed commit ID. Never automatically approve from test outcomes. Revoke access
when the reviewer rotates. Validate the actual login and association from the reviews API on a
non-production PR first. Confirm rejection of author, comment, missing marker, stale head and
withdrawn approval cases before adoption. If an App cannot satisfy the existing gate, retain
the independent account workflow. No bot exception or shared-login waiver is proposed.
