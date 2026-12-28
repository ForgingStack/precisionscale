# Release runbook

This repository publishes through PyPI Trusted Publishing. No long-lived PyPI API token belongs in GitHub secrets.

## One-time setup

1. Recheck that `precisionscale` is available on PyPI. A direct API check returned `404` on 2026-12-28, but that did not reserve the name.
2. Create the public GitHub repository and push this exact source tree.
3. On PyPI, create a **pending Trusted Publisher** with:
   - owner: the actual GitHub owner;
   - repository: the actual repository name;
   - workflow: `release.yml`;
   - environment: `pypi`.
4. Create a GitHub environment named `pypi` and require approval from a trusted maintainer. Restrict who can modify `.github/workflows/release.yml`.
5. Add the real repository, documentation, homepage, and product CTA URLs to `pyproject.toml` and the launch assets before publishing.

Trusted Publishing authenticates a specific CI identity. It does not establish that the source is safe or correct; tests, review, and the public proof remain necessary.

## Verify before release

```bash
python3 -m pip install --no-deps .
python3 -m unittest discover -s tests -v
precisionscale-verify --output release-receipt.json
python3 -m pip install build twine
python3 -m build --sdist --wheel --outdir dist .
python3 -m twine check --strict dist/*
python3 -m pip install --no-deps --force-reinstall dist/*.whl
precisionscale-verify --output installed-release-receipt.json
```

Do not publish if any test, metadata check, or proof check fails. Review both receipts and the package contents.

## Publish

1. Commit and tag the verified source as `v1.0.0`.
2. Create the GitHub release for that tag.
3. The `release.yml` workflow verifies the source, builds distributions, tests the installed wheel, and runs the public proof.
4. Approve the `pypi` environment only after reviewing that run.
5. The publish job uses OIDC Trusted Publishing and PyPI attestations.

A maintainer can also start the workflow manually. The same approval gate applies.

## Verify the public release

Use a clean environment outside the repository:

```bash
python3 -m pip install --no-deps precisionscale==1.0.0
precisionscale-verify --output public-release-receipt.json
```

Then confirm the PyPI files, attestations, project links, GitHub release, and documentation all refer to the same version. Record the public URLs in the launch measurement sheet.

## Rollback truth

PyPI releases must not be overwritten. If a release is defective, yank it with a stated reason and publish a corrected patch release. Update the public proof and release notes rather than silently replacing artifacts.
