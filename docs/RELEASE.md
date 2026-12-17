# Release checklist

Use this checklist when preparing a VIGIL version for sharing. Release or publish only to a repository you own or have permission to use.

## Before creating a release

1. Review `README.md`, `requirements.txt`, `config/config.yaml`, and this release note for current instructions.
2. Check that `.env`, local databases, private keys, and unintended user data are not included.
3. Decide which prepared datasets and model weights should accompany the release. Large caches and model artifacts are ignored by Git by default; users may need to generate or download them.
4. Run the test suite and record the actual result:

   ```bash
   python -m pytest tests -q
   ```

5. Review `docs/EVALUATION_METHODOLOGY.md` and `docs/LIMITATIONS.md` before quoting metrics. Clearly label synthetic evaluation results and any evaluation that was not run.
6. Verify the installation and startup commands in a clean environment.

## Repository and version details

Confirm that the GitHub repository belongs to the project owner or that the owner has granted access. Update the version in `pyproject.toml` and `src/vigil/__init__.py` together. Use a Git tag matching that version when publishing a release.

## Optional citation metadata

`CITATION.cff` is optional. Add one only when the project authors, affiliations, license, version, and repository URL are accurate and approved by the contributors. Do not copy author or repository details from an unrelated project.

## Optional DOI archive

For research releases that need a persistent identifier, enable an archive service such as Zenodo for the authorized GitHub repository, then publish a versioned release. Record the DOI in the paper or project documentation only after the archive has issued it.
