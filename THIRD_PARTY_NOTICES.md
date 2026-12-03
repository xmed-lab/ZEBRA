# Third-party notices

This package retains the third-party source headers and bundled license files from the local project.
This packaging step does not assign a new project-wide license to ZEBRA or relicense downloaded weights.

| Component | Source / retained notice |
| --- | --- |
| `generative_models/sgm` and its configs | [Stability AI generative-models](https://github.com/Stability-AI/generative-models); [LICENSE-CODE](generative_models/LICENSE-CODE) |
| Stability AI model notices | [Bundled model licenses](generative_models/model_licenses/) apply to the referenced models, not the ZEBRA source as a whole |
| Vendored LPIPS code | [Original LPIPS project](https://github.com/richzhang/PerceptualSimilarity); bundled [model license](generative_models/sgm/modules/autoencoding/lpips/model/LICENSE) and [loss license](generative_models/sgm/modules/autoencoding/lpips/loss/LICENSE) |
| `autoencoder/convnext.py` | Meta copyright header retained; [ConvNeXt project](https://github.com/facebookresearch/ConvNeXt) |
| `model/fmri_recon_decoder.py` | Meta copyright headers and source references retained, including [MaskFormer](https://github.com/facebookresearch/MaskFormer) |
| fMRI encoder components | Source attribution retained in `model/fmrienc_src`; pretrained encoder supplied separately by [Neuropictor](https://huggingface.co/Fudan-fMRI/neuropictor) |

The inherited Meta headers refer to an upstream root license. No replacement ZEBRA-wide license is inferred
from those references. Consult the corresponding upstream project for its full terms and provenance.
Downloaded datasets and pretrained weights retain their own distribution conditions.
