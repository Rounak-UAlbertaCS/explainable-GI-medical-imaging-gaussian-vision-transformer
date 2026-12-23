# Real-time GViT XAI demo (2D, 2D+T, 3D)

## Start
Double-click `run_streamlit_ui.bat` (close any older app window first). Final models, all in `../artifacts_gvit2_base/`:
2D = clean images, 2D+T = clean video, 3D = full synthetic 3D.

Every tab starts empty: you upload what to explain. A large highlighted banner above each live view shows the prediction.

| Tab | Upload | Live part |
|---|---|---|
| 2D Endoscopic Image XAI | One or more images (Ctrl+click several). Suggested: everything in `best_2d/` | Slideshow of all uploads, looping in the page; pick one below for the full masking analysis |
| 2D+T Video XAI Player | One video. Suggested: `best_test_video_dyed_lifted_polyp.avi`, Start 44, Run | The explained video plays at real-time speed |
| 3D Multi-View Organ XAI | Open ONE folder in `best_3d/`, select ALL 13 files (Ctrl+A: view_00…view_11.png + meta.npz). Or just that folder's `mesh.obj` (same shape, exported from meta.npz by `export_obj.py`) | Switch on "Live 360° rotation": the organ turns with the explanation on its surface, looping |

## Suggested upload files (chosen automatically from held-out test data, never hand-picked)
| Folder / file | How chosen |
|---|---|
| `best_2d/` | Best image per class (8): correct, highest p(true) × Local Reliance Score (`select_best_samples.py`, server) |
| `best_test_video_dyed_lifted_polyp.avi` | Best lesion segment over all 26 held-out lesion videos (`../lesion_demo.py`) |
| `best_3d/<class>__<sample>/` | Best 2 meshes per class (8) of all 160 synthetic test meshes: correct, attribution peak on the true lesion (`select_best_3d.py`; GViT 3D accuracy on all 160: 93.8%) |

## Without Streamlit
`run_realtime_xai.bat` / `realtime_xai.py`: plays the video in a plain window with live explanations. `best_segment_xai_preview.mp4` is a recording.

Measured on this laptop: video about 53–62 ms per explained frame, 2D about 200 ms per image, 3D about 0.4 s per mesh.
