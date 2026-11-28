# Publishing the code and getting a DOI

## 1. Create the repository

1. Create a new **public** repository on GitHub, for example `baishuihe-event-warning`.
2. Upload the contents of this folder (not the `outputs/` files).
3. Replace `your-username` in `README.md` and `CITATION.cff` with the real account name.

## 2. Check before publishing

- [ ] No real monitoring data in `data/` (only `sample_features.csv` and `README.md`)
- [ ] No absolute paths such as `D:/sci/...`
- [ ] `requirements.txt` installs cleanly
- [ ] Smoke test runs with `data/sample_features.csv`
- [ ] `LICENSE` and `CITATION.cff` have the correct author names
- [ ] No passwords, tokens or internal station files

## 3. Make a release and get a DOI

1. On GitHub: **Releases → Draft a new release**.
2. Tag: `v1.0.0`; title: `Code for event-level landslide warning benchmark`.
3. Connect the repository to Zenodo (Zenodo → Settings → GitHub → enable the repo).
4. Publish the GitHub release; Zenodo archives it and issues a DOI such as `10.5281/zenodo.1234567`.
5. Add the DOI badge to `README.md`:

```markdown
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
```

## 4. Update the manuscript

Replace the current Code availability sentence with:

> Code availability: The analysis code is available at https://github.com/USERNAME/baishuihe-event-warning (archived at https://doi.org/10.5281/zenodo.XXXXXXX). The processed data are available from the corresponding author upon reasonable request; raw monitoring data are managed by the National Field Scientific Observation and Research Station for Landslides in the Three Gorges Reservoir Area.

Also update the Cover Letter's last paragraph if it mentions code.

## 5. Suggested repository description

> Code for an event-level, rolling-origin comparison of statistical, machine-learning and deep-learning models for reservoir landslide early warning under zero-inflated monitoring data.
