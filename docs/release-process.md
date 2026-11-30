# Competition release checklist

[Versioned release notes](releases/v0.1.0.md) · [Owner presentation checklist](repository-settings.md)

## Integration and PR

`release/v0.1.0-competition` starts from `main` at `0bcc292`.
The merge base with the validated P5.5 branch was `9eed8c9`. Main had eight
merge-only commits beyond that common ancestor and the same tree. The release
branch cherry-picked P5.5 commit `3668576` with its origin recorded. The
integrated tree matched the validated P5.5 tree before release documentation
and report path sanitation.

1. Compare [the release branch against main](https://github.com/Smrbruh/qorgau-ai/compare/main...release/v0.1.0-competition)
   and open a PR with base `main` after confirming its current tip.
2. Suggested title is **QORGAU AI v0.1.0 Competition Edition**. In the body,
   link the [release notes](releases/v0.1.0.md), the P5.5 gate, the validation
   evidence in PROJECT_STATE.md, and the SBOM. State that the local gate passed
   and municipal accuracy and pilot deployment remain blocked. Include the
   candidate source SHA-256 and note the project license approval gate.
3. Review the version, security inventory, Windows smoke evidence, and archive
   manifest. Revalidate if runtime inputs or `main` change. Use the repository's
   approved merge process and preserve existing history. Back up a deployed
   SQLite database with its evidence before installing the approved release.

## Build and verify the source attachment

Use a clean checkout. Set `$releaseCommit` to the exact reviewed commit, and use an
existing output directory outside the checkout. A Git archive excludes untracked
runtime files and Git metadata.

```powershell
$releaseCommit = (git rev-parse HEAD).Trim()
$artifactDir = (Resolve-Path ..\release-output).Path
$archive = 'qorgau-ai-v0.1.0-competition.zip'
$archivePath = Join-Path $artifactDir $archive
git archive --format=zip --prefix=qorgau-ai-v0.1.0-competition/ -o $archivePath $releaseCommit
$sha256 = (Get-FileHash $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
"$sha256  $archive" | Set-Content -Encoding ascii (Join-Path $artifactDir 'SHA256SUMS.txt')
```

Open the ZIP. Expect the source, prebuilt frontend, notes, notices, manifest and
SBOM. Inspect archive paths for secrets, personal files, private recordings,
weights, database/evidence artifacts and other local outputs. Verify the SHA-256
again before upload. If the approved merge changes the source commit, regenerate
the archive and manifest for that commit. The attachment checksum is for this
ZIP and does not cover automatically generated hosting-service archives.

## Owner publication steps

An owner must confirm the project license and permission to distribute the source
and bundled files before public release. Confirm that the reviewed source has
landed in `main`. Confirm version `0.1.0` and that no `v0.1.0` tag already exists.
Create an annotated tag on the approved commit. Draft a GitHub release using the
versioned notes. Attach the verified source ZIP, checksum manifest and, if
desired, the [release cover](assets/brand/release-cover.png) and matching
CycloneDX SBOM. Install and smoke-test the ZIP
as a release artifact before making the draft public.

```powershell
git fetch origin
git tag -a v0.1.0 $releaseCommit -m 'QORGAU AI v0.1.0 Competition Edition'
git push origin refs/tags/v0.1.0
gh release create v0.1.0 --verify-tag --draft --title 'QORGAU AI v0.1.0 Competition Edition' --notes-file docs/releases/v0.1.0.md $archivePath (Join-Path $artifactDir 'SHA256SUMS.txt')
```

The operator publishes the reviewed draft through GitHub. Owners should avoid
moving an existing tag. Publish corrections as a subsequent release. Keep
runtime data, keys and operational backups under separate custody.
