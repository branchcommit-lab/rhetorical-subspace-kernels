# Attribution and data use

The MIT licence applies to the original experimental software and associated documentation. Third-party datasets, pretrained models and published corpora retain their respective licences. Original dataset text and pretrained model weights are acquired from their specified sources rather than redistributed.

| Data source | Public repository |
|---|---|
| FakeNewsNet | https://github.com/KaiDMML/FakeNewsNet |
| FalseQA | https://github.com/thunlp/FalseQA |
| CREPE | https://huggingface.co/datasets/tasksource/CREPE |
| AVeriTeC | https://github.com/MichSchli/AVeriTeC |
| BuzzfeedUSE | https://github.com/sfu-discourse-lab/Misinformation_detection |
| Synthetic headline corpora | https://doi.org/10.5281/zenodo.23955080 |

Exact file URLs, revisions, byte sizes and SHA-256 digests are specified in `data/source_acquisition.json`. CREPE uses the specified tasksource distribution; equivalence to the originator's archive is not established. Foundation-model revisions and expected file hashes are in `data/model_manifest.json`.

## Synthetic headline corpora

Wani, S., Zangana, H. M., Gulzar, Y., and Alkanan, M. (2026). *Feature guided prompting distorts synthetic fake news corpora without improving detection*. Scientific Reports. https://doi.org/10.1038/s41598-026-80297-4

Wani, S., Zangana, H. M., Gulzar, Y., and Alkanan, M. (2026). *Feature Guided Prompting Distorts Synthetic Fake News Corpora Without Improving Detection: Reproducibility Package*, version 1.0.0. Zenodo. https://doi.org/10.5281/zenodo.23955080

- Archive: [fgp-distortion.zip](https://zenodo.org/records/23955080/files/fgp-distortion.zip?download=1)
- Repository: https://github.com/branchcommit-lab/fgp-distortion
- Licence terms: [LICENSES.md](https://zenodo.org/records/23955080/files/LICENSES.md?download=1)
- SHA-256: `bacf8d614096512afc20c5786bcf7b4bc233d6c6f2c8c0e212dde1c6daf14c2b`

The source deposit licenses its original synthetic corpora under CC BY 4.0 to the extent that the contributors hold the relevant rights. The generated headlines are analysed as text distributions and are not treated as verified factual statements. Third-party materials remain subject to their own terms.
