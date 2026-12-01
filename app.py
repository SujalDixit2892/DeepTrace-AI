import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')

from pathlib import Path
from datetime import datetime
from io import BytesIO
from html import escape
import json
import logging
import gradio as gr
from gradio.themes import Soft
import pandas as pd
import numpy as np
from PIL import Image
from inference import ModelManager, classify_score, image_metadata
from video_utils import analyze_video

MODEL_PATH = os.getenv('MODEL_PATH', 'models/final_deepfake_model.keras')
LOGGER = logging.getLogger(__name__)
manager = ModelManager(MODEL_PATH)
try:
    manager.load(); MODEL_READY = True
except Exception:
    LOGGER.exception('Model initialization failed')
    MODEL_READY = False

def ensure_model():
    if not MODEL_READY: raise RuntimeError(f"Model unavailable. Check {MODEL_PATH} and dependencies.")

HISTORY_LIMIT = 25
HISTORY_COLUMNS = ['Time', 'Media', 'File', 'Assessment', 'P(fake)', 'Threshold', 'Margin']

def history_view(history):
    history = history or []
    counts = {label: sum(item['assessment'] == label for item in history)
              for label in ('FAKE', 'REAL', 'INCONCLUSIVE')}
    summary = (f"**{len(history)} recent analyses** &nbsp; · &nbsp; "
               f"FAKE **{counts['FAKE']}** &nbsp; · &nbsp; "
               f"REAL **{counts['REAL']}** &nbsp; · &nbsp; "
               f"INCONCLUSIVE **{counts['INCONCLUSIVE']}**")
    rows = [[item['time'], item['media'], item['filename'], item['assessment'],
             item['fake_score'], item['threshold'], item['margin']]
            for item in reversed(history)]
    return summary, pd.DataFrame(rows, columns=HISTORY_COLUMNS)

def record_analysis(history, media, filename, assessment, fake_score, threshold, margin):
    entry = {
        'time': datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S'),
        'media': media,
        'filename': Path(filename).name,
        'assessment': assessment,
        'fake_score': round(float(fake_score), 6),
        'threshold': float(threshold),
        'margin': float(margin),
    }
    updated = [*(history or []), entry][-HISTORY_LIMIT:]
    summary, table = history_view(updated)
    return updated, summary, table

def image_details_view(meta, decision, score, threshold, margin):
    cards = [
        ('Image file', [
            ('File name', meta['filename']),
            ('Format', meta['format']),
            ('File size', f"{meta['file_size_mb']:.3f} MB"),
            ('Original size', f"{meta['original_width']} × {meta['original_height']} px"),
            ('Resized for model', 'Yes' if meta['resized_for_model'] else 'No, already 224 × 224'),
        ]),
        ('Assessment', [
            ('Decision', decision['label']),
            ('P(fake)', f'{score:.2%}'),
            ('P(real)', f'{1 - score:.2%}'),
            ('Interpretation', decision['explanation']),
        ]),
        ('Model settings', [
            ('Model', Path(MODEL_PATH).name),
            ('Fake threshold', f'{float(threshold):.2f}'),
            ('Inconclusive margin', f'±{float(margin):.2f}'),
            ('Model input', '224 × 224 RGB; model applies EfficientNet scaling'),
        ]),
    ]
    sections = []
    for title, fields in cards:
        rows = ''.join(
            f'<div><dt>{escape(label)}</dt><dd>{escape(str(value))}</dd></div>'
            for label, value in fields
        )
        sections.append(f'<section><h3>{escape(title)}</h3><dl>{rows}</dl></section>')
    return f'<div class="image-details">{"".join(sections)}</div>'

def simulate_threshold(threshold, margin, latest):
    if not latest:
        return 'Complete an image or video analysis to simulate a different decision boundary. Changing these controls never reruns the model.'

    threshold, margin = float(threshold), float(margin)
    if latest['media'] == 'Image':
        score = latest['fake_score']
        decision = classify_score(score, threshold, margin)
        details = f"Model fake score: **{score:.2%}**."
    else:
        scores = latest['frame_scores']
        average = sum(scores) / len(scores)
        above = 100 * sum(score >= threshold for score in scores) / len(scores)
        if average >= threshold + margin and above >= 65:
            label = 'FAKE'
        elif average <= threshold - margin and above <= 35:
            label = 'REAL'
        else:
            label = 'INCONCLUSIVE'
        decision = {'label': label}
        details = f"Average fake score: **{average:.2%}** · Frames above threshold: **{above:.1f}%**."

    return (f"### {decision['label']} under current settings\n{details}\n\n"
            f"Threshold **{threshold:.2f}** · Inconclusive margin **±{margin:.2f}**\n\n"
            "_Simulation only: the model score is unchanged, and the original analysis record is not modified._")

def run_image(path, threshold, margin, history, latest, progress=gr.Progress()):
    try:
        ensure_model()
        if not path: raise ValueError('Upload an image first.')
        progress(.15, desc='Checking image')
        meta = image_metadata(path)
        progress(.4, desc='Running model')
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'))
        model_input = manager.preprocess_rgb(rgb).astype(np.uint8)
        score = manager.predict_rgb(rgb)
        decision = classify_score(score, float(threshold), float(margin))
        progress(1, desc='Complete')
        md = f"### {decision['label']}\n\n**Fake score** · {score:.1%}"
        details = image_details_view(meta, decision, score, threshold, margin)
        history, summary, table = record_analysis(history, 'Image', path, decision['label'],
                                                  score, threshold, margin)
        latest = {'media': 'Image', 'fake_score': score}
        empty_compression = pd.DataFrame(columns=['Version', 'P(fake)'])
        return (md, details, {**meta, 'assessment': decision['label'], 'fake_score': round(score, 6),
                     'real_score': round(1-score, 6), 'threshold': float(threshold),
                     'uncertainty_margin': float(margin), 'model': Path(MODEL_PATH).name,
                     'model_input': '224x224 RGB float32; model applies internal EfficientNet scaling'},
                history, latest, summary, table, path, model_input, None, empty_compression)
    except Exception as exc:
        summary, table = history_view(history)
        empty_compression = pd.DataFrame(columns=['Version', 'P(fake)'])
        return (f'### Image analysis failed\n{exc}', '', {}, history or [], latest, summary, table,
                None, None, None, empty_compression)

def run_video(path, threshold, margin, history, latest, progress=gr.Progress()):
    try:
        ensure_model()
        if not path: raise ValueError('Upload a video first.')
        result = analyze_video(path, manager.predict_rgb, float(threshold), float(margin), progress)
        frame_scores = result.pop('frame_scores')
        md = (f"### {result['assessment']}\n\n"
              f"**Average P(fake)** · {result['average_fake_score']:.1%}  \n"
              f"**Frame agreement** · {result['frames_above_threshold_percent']:.0f}%"
              f" &nbsp; · &nbsp; **Peak** · {result['highest_frame_timestamp']}")
        chart = pd.DataFrame(result.pop('chart_data'))
        gallery = result.pop('previews')
        frame_evidence = result.pop('frame_evidence')
        first_frame = frame_evidence[0] if frame_evidence else None
        selected_details = (
            f"**{first_frame['timestamp']}** · **P(fake) {first_frame['score']:.1%}**"
            if first_frame else ''
        )
        segment_table = pd.DataFrame(
            [[segment['start_timestamp'], segment['end_timestamp'],
              segment['sampled_frames'], segment['peak_fake_score']]
             for segment in result['high_score_segments']],
            columns=['Start', 'End', 'Samples', 'Peak P(fake)'],
        )
        result['model'] = Path(MODEL_PATH).name
        os.makedirs('outputs', exist_ok=True)
        report_path = os.path.join('outputs', 'video_analysis_report.json')
        with open(report_path, 'w', encoding='utf-8') as report_file:
            json.dump(result, report_file, indent=2)
        history, summary, table = record_analysis(history, 'Video', path, result['assessment'],
                                                  result['average_fake_score'], threshold, margin)
        latest = {'media': 'Video', 'frame_scores': frame_scores}
        return (md, result, chart, gallery, report_path, history, latest, summary, table,
                frame_evidence, first_frame['image'] if first_frame else None,
                selected_details, segment_table)
    except Exception as exc:
        summary, table = history_view(history)
        return (f'### Video analysis failed\n{exc}', {},
                pd.DataFrame(columns=['timestamp','score','series']), [], None,
                history or [], latest, summary, table, [], None, '',
                pd.DataFrame(columns=['Start','End','Samples','Peak P(fake)']))

def select_video_frame(frame_evidence, event: gr.SelectData):
    index = event.index
    if not isinstance(index, int) or not 0 <= index < len(frame_evidence or []):
        return None, ''
    frame = frame_evidence[index]
    return frame['image'], f"**{frame['timestamp']}** · **P(fake) {frame['score']:.1%}**"

def run_gradcam(path):
    ensure_model()
    if not path: raise ValueError('Upload an image before generating Grad-CAM.')
    image_metadata(path)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'))
    return manager.gradcam_rgb(rgb)

def run_compression_test(path):
    ensure_model()
    if not path: raise ValueError('Upload an image before running the comparison.')
    image_metadata(path)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'))

    rows = [['Original', manager.predict_rgb(rgb)]]
    source = Image.fromarray(rgb)
    for quality in (90, 70, 50):
        compressed = BytesIO()
        source.save(compressed, format='JPEG', quality=quality)
        compressed.seek(0)
        with Image.open(compressed) as image:
            score = manager.predict_rgb(np.asarray(image.convert('RGB')))
        rows.append([f'JPEG {quality}%', score])
    return pd.DataFrame(rows, columns=['Version', 'P(fake)'])

CSS = """
:root{color-scheme:dark}
body,.gradio-container{background:#080e18!important}
html,body,#root{width:100%;min-width:0;margin:0}
.gradio-container{width:100%!important;max-width:1440px!important;min-width:0;min-height:100vh;box-sizing:border-box;margin:0 auto!important;padding:clamp(14px,2.4vw,32px)!important}
.gradio-container,.gradio-container button,.gradio-container input{font-family:Inter,ui-sans-serif,system-ui,sans-serif}
.analysis-layout{align-items:stretch}
.analysis-layout>.column{min-width:0!important;max-width:100%;flex:1 1 0!important}
@media(min-width:680px){.analysis-layout{flex-flow:row nowrap!important}}
@media(max-width:679px){.analysis-layout{flex-direction:column!important}.analysis-layout>.column{width:100%!important;max-width:100%!important;flex:initial!important}}
#topbar{padding:8px 4px 18px;border-bottom:1px solid #1c2a3c;margin-bottom:20px}
#brand{color:#e8f1fb!important;font-size:15px;font-weight:750;letter-spacing:.08em}
#brand p{color:#e8f1fb!important;margin:0}
#hero{background:radial-gradient(ellipse at 85% 10%,#153b48 0,#102536 38%,#101a2b 82%);border:1px solid #244256;border-radius:18px;padding:24px 28px;margin-bottom:18px}
#hero h1{color:#f3f7fc;letter-spacing:-.04em;font-size:clamp(26px,4vw,36px);margin:6px 0}
#hero p{color:#aabbd0;max-width:760px;margin:0}
.result{background:#0e1826!important;border:1px solid #29445a!important;border-radius:14px!important;padding:18px!important;min-height:100px}
.result h3{color:#ecf5ff}
.image-details{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
.image-details section{background:#0e1826;border:1px solid #29445a;border-radius:12px;padding:14px}
.image-details h3{color:#ecf5ff;font-size:15px;margin:0 0 12px}
.image-details dl{display:grid;gap:9px;margin:0}
.image-details dl div{display:grid;grid-template-columns:minmax(0,1fr);gap:4px;min-width:0}
.image-details dt{color:#9aadc2;font-size:12px}
.image-details dd{color:#e3edf8;font-weight:600;margin:0;text-align:left;overflow-wrap:anywhere;line-height:1.45}
.gradio-container button.primary{background:#18a999!important;border:0!important;color:#061a1b!important;font-weight:700}
.gradio-container button.primary:hover{background:#38c8b7!important}
.gradio-container .tab-nav{border-bottom:1px solid #203148;margin-bottom:16px}
.gradio-container button.selected{color:#67dfce!important;border-color:#32b9a8!important}
.gradio-container label{color:#c6d3e2!important}
.gradio-container input,.gradio-container textarea{background:#0b1421!important}
footer{display:none!important}
"""
with gr.Blocks(title='DeepTrace AI | Media Screening', theme=Soft(primary_hue='cyan',secondary_hue='blue',neutral_hue='slate'), css=CSS, fill_width=True) as demo:
    with gr.Row(elem_id='topbar'):
        gr.Markdown('DEEPTRACE  /  MEDIA SCREENING', elem_id='brand')
    with gr.Column(elem_id='hero'):
        gr.Markdown('# Media review, made clear.')
        gr.Markdown('Analyze an image or video, then open only the evidence you want to inspect.')

    with gr.Accordion('Analysis settings', open=False):
        with gr.Row():
            threshold = gr.Slider(.1,.9,value=.5,step=.01,label='Fake decision threshold')
            margin = gr.Slider(0,.2,value=.05,step=.01,label='Inconclusive margin')

    history_state = gr.State([])
    latest_state = gr.State(None)
    video_frame_state = gr.State([])
    with gr.Accordion('Session insights', open=False):
        history_summary = gr.Markdown('**0 recent analyses** &nbsp; · &nbsp; FAKE **0** &nbsp; · &nbsp; REAL **0** &nbsp; · &nbsp; INCONCLUSIVE **0**')
        history_table = gr.Dataframe(headers=HISTORY_COLUMNS,
                                     datatype=['str','str','str','str','number','number','number'],
                                     value=[], interactive=False, label='Recent analyses')
        threshold_simulator = gr.Markdown(
            'Complete an analysis to simulate a different decision boundary without rerunning the model.'
        )

    with gr.Tabs():
        with gr.Tab('Image'):
            with gr.Row(elem_classes=['analysis-layout']):
                with gr.Column(scale=5):
                    image_in = gr.Image(type='filepath', sources=['upload'], label='Upload an image', height=330)
                    with gr.Row():
                        image_btn = gr.Button('Analyze image', variant='primary')
                        image_clear = gr.Button('Clear')
                with gr.Column(scale=5):
                    image_result = gr.Markdown('### Assessment\n\nYour result will appear here.', elem_classes=['result'])
                    with gr.Accordion('Technical details', open=False):
                        image_details = gr.HTML()
                        with gr.Accordion('Raw analysis data', open=False):
                            image_json = gr.JSON(label='Analysis data')
            with gr.Accordion('Visual evidence', open=False):
                with gr.Row():
                    original_preview = gr.Image(label='Uploaded image', interactive=False)
                    model_input_preview = gr.Image(label='Model input · 224 × 224', interactive=False)
                with gr.Row(elem_classes=['analysis-layout']):
                    with gr.Column(scale=5):
                        gradcam_btn = gr.Button('Generate Grad-CAM')
                        gradcam_output = gr.Image(label='Grad-CAM overlay', interactive=False)
                    with gr.Column(scale=5):
                        compression_btn = gr.Button('Compare compression')
                        compression_table = gr.Dataframe(
                            headers=['Version', 'P(fake)'],
                            datatype=['str', 'number'],
                            value=[],
                            interactive=False,
                            label='Score by image version',
                        )
            image_btn.click(run_image,
                            [image_in,threshold,margin,history_state,latest_state],
                            [image_result,image_details,image_json,history_state,latest_state,history_summary,
                             history_table,original_preview,model_input_preview,gradcam_output,
                             compression_table])
            gradcam_btn.click(run_gradcam, [image_in], [gradcam_output])
            compression_btn.click(run_compression_test, [image_in], [compression_table])
            image_in.change(
                lambda _: (None, None, None, pd.DataFrame(columns=['Version', 'P(fake)'])),
                [image_in],
                [original_preview,model_input_preview,gradcam_output,compression_table],
                queue=False,
            )
            image_clear.click(
                lambda: (None, '', '', {}, None, None, None,
                         pd.DataFrame(columns=['Version', 'P(fake)'])),
                outputs=[image_in,image_result,image_details,image_json,original_preview,
                         model_input_preview,gradcam_output,compression_table],
            )
        with gr.Tab('Video'):
            with gr.Row(elem_classes=['analysis-layout']):
                with gr.Column(scale=5):
                    video_in = gr.Video(sources=['upload'], label='Upload a video', height=300)
                    with gr.Row():
                        video_btn = gr.Button('Analyze video',variant='primary')
                        video_clear = gr.Button('Clear')
                with gr.Column(scale=5):
                    video_result = gr.Markdown('### Assessment\n\nYour result will appear here.', elem_classes=['result'])
            with gr.Accordion('Frame evidence', open=False):
                video_plot = gr.LinePlot(x='timestamp', y='score', color='series',
                                         title='Frame scores and trend', x_title='Time (seconds)',
                                         y_title='P(fake)', y_lim=[0,1], height=280)
                gr.Markdown('Click a sampled frame to inspect it at a larger size.')
                video_gallery = gr.Gallery(label='Highest-scoring sampled frames',
                                           columns=3, height=230, object_fit='contain')
                with gr.Row():
                    video_selected_frame = gr.Image(label='Selected frame', interactive=False)
                    video_selected_details = gr.Markdown()
                video_segments = gr.Dataframe(
                    headers=['Start', 'End', 'Samples', 'Peak P(fake)'],
                    datatype=['str', 'str', 'number', 'number'],
                    value=[],
                    interactive=False,
                    label='Segments at analysis threshold',
                )
            with gr.Accordion('Technical details', open=False):
                video_json = gr.JSON(label='Analysis data')
                video_report = gr.File(label='Download analysis report')
            video_btn.click(run_video,
                            [video_in,threshold,margin,history_state,latest_state],
                            [video_result,video_json,video_plot,video_gallery,video_report,
                             history_state,latest_state,history_summary,history_table,
                             video_frame_state,video_selected_frame,video_selected_details,
                             video_segments])
            video_gallery.select(select_video_frame, [video_frame_state],
                                 [video_selected_frame,video_selected_details],
                                 show_progress='hidden')
            video_clear.click(
                lambda: (None, '', {}, pd.DataFrame(columns=['timestamp','score','series']),
                         [], None, [], None, '',
                         pd.DataFrame(columns=['Start','End','Samples','Peak P(fake)'])),
                outputs=[video_in,video_result,video_json,video_plot,video_gallery,video_report,
                         video_frame_state,video_selected_frame,video_selected_details,video_segments],
            )
        threshold.input(simulate_threshold, [threshold,margin,latest_state], threshold_simulator, queue=False)
        margin.input(simulate_threshold, [threshold,margin,latest_state], threshold_simulator, queue=False)
        latest_state.change(simulate_threshold, [threshold,margin,latest_state], threshold_simulator, queue=False)

if __name__ == '__main__':
    demo.queue(default_concurrency_limit=1, max_size=8).launch(server_name='0.0.0.0', server_port=int(os.getenv('PORT','7860')))
