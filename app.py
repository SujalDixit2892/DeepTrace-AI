import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')

from pathlib import Path
from datetime import datetime
import json
import tempfile
import gradio as gr
from gradio.themes import Soft
import pandas as pd
from inference import ModelManager, classify_score, image_metadata
from video_utils import analyze_video

MODEL_PATH = os.getenv('MODEL_PATH', 'models/final_deepfake_model.keras')
manager = ModelManager(MODEL_PATH)
try:
    manager.load(); MODEL_READY = True; MODEL_STATUS = 'Model loaded — CPU inference ready.'
except Exception as exc:
    MODEL_READY = False; MODEL_STATUS = f'Model unavailable: {exc}'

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
        score = manager.predict_image_path(path)
        decision = classify_score(score, float(threshold), float(margin))
        progress(1, desc='Complete')
        md = f"""### {decision['label']}\n{decision['explanation']}\n\n| Measure | Result |\n|---|---:|\n| Fake score | **{score:.2%}** |\n| Real score | **{1-score:.2%}** |\n| Threshold | {float(threshold):.2f} |\n| Uncertainty margin | ±{float(margin):.2f} |\n\n_Model output scores are not calibrated forensic probabilities._"""
        history, summary, table = record_analysis(history, 'Image', path, decision['label'],
                                                  score, threshold, margin)
        latest = {'media': 'Image', 'fake_score': score}
        return (md, {**meta, 'assessment': decision['label'], 'fake_score': round(score, 6),
                     'real_score': round(1-score, 6), 'threshold': float(threshold),
                     'uncertainty_margin': float(margin), 'model': Path(MODEL_PATH).name,
                     'model_input': '224x224 RGB float32; model applies internal EfficientNet scaling'},
                history, latest, summary, table)
    except Exception as exc:
        summary, table = history_view(history)
        return f'### Image analysis failed\n{exc}', {}, history or [], latest, summary, table

def run_video(path, threshold, margin, history, latest, progress=gr.Progress()):
    try:
        ensure_model()
        if not path: raise ValueError('Upload a video first.')
        result = analyze_video(path, manager.predict_rgb, float(threshold), float(margin), progress)
        frame_scores = result.pop('frame_scores')
        md = f"""### {result['assessment']}\n{result['explanation']}\n\n| Measure | Result |\n|---|---:|\n| Average fake score | **{result['average_fake_score']:.2%}** |\n| Average real score | **{result['average_real_score']:.2%}** |\n| Frames above threshold | {result['frames_above_threshold_percent']:.1f}% |\n| Sampled frames | {result['sampled_frames']} |\n| Duration | {result['duration_seconds']:.1f} seconds |\n| Highest-scoring frame | {result['highest_frame_timestamp']} |\n\n**Limitation:** This applies an image classifier to sampled frames. It does not analyze temporal consistency, audio, lip-sync, or motion; it is not a definitive forensic conclusion."""
        chart = pd.DataFrame(result.pop('chart_data'))
        gallery = result.pop('previews')
        result['model'] = Path(MODEL_PATH).name
        os.makedirs('outputs', exist_ok=True)
        report_path = os.path.join('outputs', 'video_analysis_report.json')
        with open(report_path, 'w', encoding='utf-8') as report_file:
            json.dump(result, report_file, indent=2)
        history, summary, table = record_analysis(history, 'Video', path, result['assessment'],
                                                  result['average_fake_score'], threshold, margin)
        latest = {'media': 'Video', 'frame_scores': frame_scores}
        return md, result, chart, gallery, report_path, history, latest, summary, table
    except Exception as exc:
        summary, table = history_view(history)
        return (f'### Video analysis failed\n{exc}', {},
                pd.DataFrame(columns=['timestamp','p_fake']), [], None,
                history or [], latest, summary, table)

CSS = """
:root{color-scheme:dark}
body,.gradio-container{background:#080e18!important}
.gradio-container{max-width:1380px!important;margin:auto!important;padding:24px!important}
.gradio-container,.gradio-container button,.gradio-container input{font-family:Inter,ui-sans-serif,system-ui,sans-serif}
#topbar{padding:10px 4px 20px;border-bottom:1px solid #1c2a3c;margin-bottom:22px}
#brand{color:#e8f1fb!important;font-size:15px;font-weight:750;letter-spacing:.08em}
#brand p{color:#e8f1fb!important;margin:0}
.eyebrow{color:#55d6c2;font-size:11px;font-weight:700;letter-spacing:.15em;text-transform:uppercase}
.eyebrow p{color:#55d6c2!important;margin:0}
#hero{background:radial-gradient(ellipse at 85% 10%,#153b48 0,#102536 38%,#101a2b 82%);border:1px solid #244256;border-radius:18px;padding:30px 32px;margin-bottom:18px}
#hero h1{color:#f3f7fc;letter-spacing:-.04em;font-size:clamp(28px,4vw,40px);margin:8px 0}
#hero p{color:#aabbd0;max-width:760px}
.status-card,.metric-card,.panel{background:#0e1826!important;border:1px solid #203148!important;border-radius:14px!important}
.metric-card{padding:16px 18px;min-height:96px}
.metric-card h3{color:#8ea4bb;font-size:12px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;margin:0 0 8px}
.metric-card p{color:#e7f2fc;font-size:19px;font-weight:700;margin:0}
.section-title h2{color:#e9f1fb;font-size:19px;letter-spacing:-.02em}
.section-title p,.muted p{color:#91a4ba;font-size:13px}
.panel{padding:20px!important}
.result{background:#0e1826!important;border:1px solid #29445a!important;border-radius:14px!important;padding:18px!important;min-height:150px}
.result h3{color:#ecf5ff}
.gradio-container button.primary{background:#18a999!important;border:0!important;color:#061a1b!important;font-weight:700}
.gradio-container button.primary:hover{background:#38c8b7!important}
.gradio-container .tab-nav{border-bottom:1px solid #203148}
.gradio-container button.selected{color:#67dfce!important;border-color:#32b9a8!important}
.gradio-container label{color:#c6d3e2!important}
.gradio-container input,.gradio-container textarea{background:#0b1421!important}
footer{display:none!important}
"""
with gr.Blocks(title='DeepTrace AI | Media Screening', theme=Soft(primary_hue='cyan',secondary_hue='blue',neutral_hue='slate'), css=CSS) as demo:
    with gr.Row(elem_id='topbar'):
        gr.Markdown('DEEPTRACE  /  MEDIA SCREENING', elem_id='brand')
        gr.Markdown('PRIVATE BY DESIGN  ·  CPU INFERENCE', elem_classes=['eyebrow'])
    with gr.Column(elem_id='hero'):
        gr.Markdown('MEDIA AUTHENTICITY WORKSPACE', elem_classes=['eyebrow'])
        gr.Markdown('# Screen media. Review the evidence.')
        gr.Markdown('A local, AI-assisted first-pass review of images and sampled video frames. Scores are indicators for human review, not forensic conclusions.')
        gr.Markdown(f'**System status:** {MODEL_STATUS}', elem_classes=['muted'])

    with gr.Row():
        with gr.Column(elem_classes=['metric-card']):
            gr.Markdown('### Inference runtime\nCPU only')
        with gr.Column(elem_classes=['metric-card']):
            gr.Markdown('### Image screening\nUp to 20 MB')
        with gr.Column(elem_classes=['metric-card']):
            gr.Markdown('### Video screening\nUp to 60 seconds')
        with gr.Column(elem_classes=['metric-card']):
            gr.Markdown('### Frame sampling\nApproximately 1 FPS')

    with gr.Row(elem_classes=['section-title']):
        gr.Markdown('## Analysis workspace\nChoose a media type to begin. Adjust the decision settings below before running an analysis.')
    with gr.Accordion('Decision settings', open=False):
        with gr.Row():
            threshold = gr.Slider(.1,.9,value=.5,step=.01,label='Fake decision threshold')
            margin = gr.Slider(0,.2,value=.05,step=.01,label='Inconclusive margin')
        gr.Markdown('Scores near the decision boundary are reported as inconclusive. These controls change the displayed classification, not the underlying model score.', elem_classes=['muted'])

    history_state = gr.State([])
    latest_state = gr.State(None)
    with gr.Tabs():
        with gr.Tab('Overview'):
            with gr.Row(elem_classes=['section-title']):
                gr.Markdown('## Session activity\nHistory is kept in this Gradio session only. Uploaded files are not added to the history.')
            history_summary = gr.Markdown('**0 recent analyses** &nbsp; · &nbsp; FAKE **0** &nbsp; · &nbsp; REAL **0** &nbsp; · &nbsp; INCONCLUSIVE **0**', elem_classes=['panel'])
            history_table = gr.Dataframe(headers=HISTORY_COLUMNS,
                                         datatype=['str','str','str','str','number','number','number'],
                                         value=[], interactive=False, label='Recent analyses (up to 25)')
            with gr.Column(elem_classes=['panel']):
                gr.Markdown('## Threshold simulator')
                threshold_simulator = gr.Markdown('Complete an image or video analysis to simulate a different decision boundary. Changing these controls never reruns the model.', elem_classes=['result'])
            with gr.Row():
                with gr.Column(elem_classes=['panel']):
                    gr.Markdown('## Image analysis')
                    gr.Markdown('Screen a single image with the trained image classifier. Review the score, input metadata, and technical details.')
                    gr.Markdown('**Accepted:** JPG, PNG, WEBP · **Limit:** 20 MB')
                with gr.Column(elem_classes=['panel']):
                    gr.Markdown('## Video analysis')
                    gr.Markdown('Sample frames from a short clip and inspect how the model score changes over time.')
                    gr.Markdown('**Accepted:** MP4, MOV, WEBM · **Limit:** 100 MB / 60 sec')
            with gr.Column(elem_classes=['panel']):
                gr.Markdown('## Interpreting results')
                gr.Markdown('The model estimates a fake score for each image or sampled frame. Video analysis aggregates image-level predictions; it does not analyze motion, audio, lip-sync, or temporal consistency. Treat results as screening signals and verify important findings independently.')
        with gr.Tab('Image analysis'):
            with gr.Row():
                with gr.Column(scale=5, elem_classes=['panel']):
                    gr.Markdown('## Image input')
                    image_in = gr.Image(type='filepath', sources=['upload'], label='Upload image (JPG / PNG / WEBP)', height=330)
                    with gr.Row():
                        image_btn = gr.Button('Analyze image', variant='primary')
                        image_clear = gr.Button('Clear')
                with gr.Column(scale=5):
                    gr.Markdown('## Assessment', elem_classes=['section-title'])
                    image_result = gr.Markdown('Upload an image to see its screening result.', elem_classes=['result'])
                    image_json = gr.JSON(label='Technical details')
            image_btn.click(run_image,
                            [image_in,threshold,margin,history_state,latest_state],
                            [image_result,image_json,history_state,latest_state,history_summary,history_table])
            image_clear.click(lambda: (None,'',{}),outputs=[image_in,image_result,image_json])
        with gr.Tab('Video analysis'):
            with gr.Row():
                with gr.Column(scale=5, elem_classes=['panel']):
                    gr.Markdown('## Video input')
                    video_in = gr.Video(sources=['upload'], label='Upload video (MP4 / MOV / WEBM)', height=300)
                    gr.Markdown('Limit: 100 MB, 60 seconds, approximately 1 sampled frame per second.', elem_classes=['muted'])
                    with gr.Row():
                        video_btn = gr.Button('Analyze video',variant='primary')
                        video_clear = gr.Button('Clear')
                with gr.Column(scale=5):
                    gr.Markdown('## Assessment', elem_classes=['section-title'])
                    video_result = gr.Markdown('Upload a video to see its screening result.', elem_classes=['result'])
                    video_json = gr.JSON(label='Technical details')
            video_plot = gr.LinePlot(x='timestamp',y='p_fake',title='Frame score over time',x_title='Time (seconds)',y_title='P(fake)',y_lim=[0,1],height=280)
            video_gallery = gr.Gallery(label='Sampled frame previews',columns=3,height=230,object_fit='contain')
            video_report = gr.File(label='Download analysis report (JSON)')
            video_btn.click(run_video,
                            [video_in,threshold,margin,history_state,latest_state],
                            [video_result,video_json,video_plot,video_gallery,video_report,
                             history_state,latest_state,history_summary,history_table])
            video_clear.click(lambda: (None,'',{},pd.DataFrame(columns=['timestamp','p_fake']),[],None),outputs=[video_in,video_result,video_json,video_plot,video_gallery,video_report])
        threshold.input(simulate_threshold, [threshold,margin,latest_state], threshold_simulator, queue=False)
        margin.input(simulate_threshold, [threshold,margin,latest_state], threshold_simulator, queue=False)
        latest_state.change(simulate_threshold, [threshold,margin,latest_state], threshold_simulator, queue=False)
    gr.Markdown('---\n**Model note:** real = 0, fake = 1. Video screening applies this image classifier to sampled frames; results are not calibrated forensic probabilities.')

if __name__ == '__main__':
    demo.queue(default_concurrency_limit=1, max_size=8).launch(server_name='0.0.0.0', server_port=int(os.getenv('PORT','7860')))
