import os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import pyttsx3
from moviepy.editor import ImageClip, AudioFileClip, concatenate_videoclips, CompositeVideoClip, ColorClip

ASSETS = r"D:\antigravity projects\orange_model_datamining\video_assets"
FFMPEG = r"C:\Users\BusyBoy\AppData\Local\Programs\Python\Python312\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
W, H = 1920, 1080

def pitch_shift_male(src, dst):
    subprocess.run([FFMPEG, "-y", "-i", src, "-af", "asetrate=44100*0.8,aresample=44100,atempo=1.25", dst],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def tts(text, out_wav):
    e = pyttsx3.init()
    e.setProperty("rate", 165)
    e.save_to_file(text, out_wav)
    e.runAndWait()
    male = out_wav.replace(".wav", "_male.wav")
    pitch_shift_male(out_wav, male)
    return male

def make_title_card(title, subtitle=None, out_path=None):
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    # gradient-ish: draw bars
    for y in range(H):
        r = int(15 + (40-15)*(y/H))
        g = int(23 + (50-23)*(y/H))
        b = int(42 + (80-42)*(y/H))
        draw.line([(0,y),(W,y)], fill=(r,g,b))
    font_big = ImageFont.truetype("arialbd.ttf", 72)
    font_sub = ImageFont.truetype("arial.ttf", 36)
    # title centered
    bbox = draw.textbbox((0,0), title, font=font_big)
    tw = bbox[2]-bbox[0]
    draw.text(((W-tw)//2, H//2-80), title, font=font_big, fill=(255,140,0))
    if subtitle:
        bbox2 = draw.textbbox((0,0), subtitle, font=font_sub)
        tw2 = bbox2[2]-bbox2[0]
        draw.text(((W-tw2)//2, H//2+20), subtitle, font=font_sub, fill=(200,210,230))
    # branding
    brand = "TNSPARK DataFlow"
    bb = draw.textbbox((0,0), brand, font=font_sub)
    draw.text(((W-(bb[2]-bb[0]))//2, 60), brand, font=font_sub, fill=(255,140,0))
    if out_path:
        img.save(out_path)
    return img

def fit_image(path):
    img = Image.open(path).convert("RGB")
    # fit into 1920x1080 with dark background
    canvas = Image.new("RGB", (W,H), (15,23,42))
    ratio = min(W/img.width, H/img.height)
    new = img.resize((int(img.width*ratio), int(img.height*ratio)), Image.LANCZOS)
    x = (W-new.width)//2
    y = (H-new.height)//2
    canvas.paste(new, (x,y))
    return np.array(canvas)

# Narration segments: (title, subtitle, narration, [screenshot files])
segments = [
 ("Intro", None, "Welcome to TNSPARK DataFlow, a visual data mining and machine learning web application. In this demo, we will explore eight data science and data mining project types you can build using example datasets.", []),
 ("Project 1: Classification", "Iris / Titanic datasets", "Project one: Classification. Using the Iris dataset, we build decision tree, logistic regression, and random forest models. Test and Score compares them with five fold cross validation, and the confusion matrix shows prediction accuracy.", ["01_iris_canvas.jpg","02_iris_datatable.jpg","03_iris_scatter.jpg","04_iris_eval.jpg","05_iris_cm.jpg"]),
 ("Project 2: Regression", "Housing dataset", "Project two: Regression. Using the Housing dataset, we train linear regression, ridge, and decision tree regressor to predict house prices, then evaluate with mean squared error and R squared.", ["10_housing_canvas.jpg","11_housing_eval.jpg"]),
 ("Project 3: Clustering", "Wine dataset", "Project three: Clustering. Using the Wine dataset, we preprocess features, then apply k means clustering to discover three natural groups.", ["08_pca_canvas.jpg"]),
 ("Project 4: Dimensionality Reduction", "Wine dataset (PCA)", "Project four: Dimensionality Reduction and Visualization. Using PCA on the Wine dataset, we reduce features to two principal components and visualize them in a scatter plot.", ["08_pca_canvas.jpg","09_pca_scatter.jpg"]),
 ("Project 5: Exploratory Data Analysis", "Any dataset", "Project five: Exploratory Data Analysis. Feature statistics, distributions, and correlation matrices help you understand any dataset before modeling.", ["12_featstats.jpg","03_iris_scatter.jpg"]),
 ("Project 6: Data Preprocessing", "Select / Impute / Scale", "Project six: Data Preprocessing. Select columns, impute missing values, scale features, and split data into train and test sets.", ["06_titanic_canvas.jpg"]),
 ("Project 7: Model Comparison", "Test & Score", "Project seven: Model Comparison and Evaluation. Test and Score benchmarks multiple models side by side, with confusion matrix and per sample predictions.", ["04_iris_eval.jpg","05_iris_cm.jpg","13_predictions.jpg"]),
 ("Project 8: End-to-End ML", "Built-in templates", "Project eight: End to End Machine Learning. The built in templates run the complete pipeline from raw CSV to trained model and evaluation.", ["06_titanic_canvas.jpg","07_titanic_eval.jpg"]),
 ("Outro", None, "Thank you for watching. TNSPARK DataFlow makes data mining simple, visual, and interactive. Start building your own projects today.", []),
]

clips = []
for title, sub, narr, shots in segments:
    # title card
    card_path = os.path.join(ASSETS, f"card_{title.replace(' ','_').replace(':','')}.png")
    make_title_card(title, sub, card_path)
    audio_path = tts(narr, os.path.join(ASSETS, f"audio_{title.replace(' ','_').replace(':','')}.wav"))
    # duration from audio
    ac = AudioFileClip(audio_path)
    dur = max(ac.duration, 4.0)
    # title card clip for 2s (or dur if short)
    title_dur = min(3.0, dur)
    title_clip = ImageClip(card_path).set_duration(title_dur)
    clips.append(title_clip.set_audio(ac.subclip(0, title_dur)) if False else title_clip)
    # We'll set audio on a composite instead: simpler - attach audio to first clip of segment
    # screenshot clips
    shot_clips = []
    if shots:
        per = (dur - title_dur) / len(shots) if len(shots)>0 else 0
        per = max(per, 3.0)
        for sh in shots:
            img = fit_image(os.path.join(ASSETS, sh))
            ic = ImageClip(img).set_duration(per)
            shot_clips.append(ic)
    # attach audio to title clip (full segment audio) by making title clip duration dur? Instead: make title clip dur then screenshots; put audio on title clip only (audio plays over whole segment? moviepy audio on one clip only plays during that clip)
    # Better: concatenate title+shots into one segment clip with audio over whole segment.
    seg_clips = [ImageClip(card_path).set_duration(title_dur)] + [ImageClip(fit_image(os.path.join(ASSETS, sh))).set_duration(max((dur-title_dur)/max(len(shots),1),3.0)) for sh in shots] if shots else [ImageClip(card_path).set_duration(dur)]
    # total duration
    seg_total = sum(c.duration for c in seg_clips)
    # pad audio to seg_total
    if ac.duration < seg_total:
        # extend by silence: use composite with ColorClip? Simpler: trim audio to min; if shorter, just use ac (audio ends early) acceptable
        pass
    seg_video = concatenate_videoclips(seg_clips, method="compose")
    seg_video = seg_video.set_audio(ac)
    clips.append(seg_video)

final = concatenate_videoclips(clips, method="compose")
out = os.path.join(ASSETS, "TNSPARK_DataFlow_Demo.mp4")
final.write_videofile(out, fps=24, codec="libx264", audio_codec="aac", threads=4)
print("DONE:", out)
final.close()
for c in clips:
    try: c.close()
    except: pass
