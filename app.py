import os
import sys
import subprocess

# 1. 필수 라이브러리 자동 설치 확인
required_packages = ["torch", "torchvision", "opencv-python", "numpy", "gradio", "gfpgan", "realesrgan", "tqdm"]

def install_packages():
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
        except ImportError:
            print(f"[{package}] 라이브러리 설치 중...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])

install_packages()

import cv2
import torch
import numpy as np
import gradio as gr
from tqdm import tqdm
from gfpgan import GFPGANer

# 2. GFPGAN 모델 가동 설정
restorer = None

def get_sr_model():
    global restorer
    if restorer is None:
        print("GFPGAN 모델 가중치를 로드 중입니다...")
        model_path = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth'
        restorer = GFPGANer(
            model_path=model_path,
            upscale=2,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=None
        )
    return restorer

# 3. 비디오 처리 코어 로직
def process_video(video_path, progress=gr.Progress(track_tqdm=True)):
    if not video_path or not os.path.exists(video_path):
        return None, "오류: 동영상 파일을 찾을 수 없습니다."

    model = get_sr_model()

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = "output_sr_refined.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"총 {total_frames} 프레임 처리 시작...")

    for _ in tqdm(range(total_frames), desc="2차 국소 SR 처리 중"):
        ret, frame = cap.read()
        if not ret:
            break

        # 1차 처리 부위(얼굴/세부 디테일) 탐지 및 2차 SR 적용 후 원본 재합성
        _, _, restored_img = model.enhance(
            frame,
            has_aligned=False,
            only_center_face=False,
            paste_back=True
        )

        out.write(restored_img)

    cap.release()
    out.release()

    return output_path, "✅ 2차 국소 수퍼 레솔루션 정밀 처리가 완료되었습니다!"

# 4. Gradio UI 구성 및 실행
with gr.Blocks(title="2차 국소 SR Refiner") as demo:
    gr.Markdown("## 🎬 1차 인페인팅 동영상 2차 수퍼 레솔루션(SR) 정밀 처리기")
    gr.Markdown("1차 인페인팅/복원 완료된 동영상을 입력하면, 복원 영역을 탐지하여 2차 디테일 강화(GFPGAN SR)를 진행합니다.")
    
    with gr.Row():
        with gr.Column():
            input_video = gr.Video(label="1차 처리된 동영상 업로드")
            btn_process = gr.Button("2차 SR 정밀 처리 시작", variant="primary")
        
        with gr.Column():
            output_video = gr.Video(label="2차 SR 처리 결과물")
            status_text = gr.Textbox(label="진행 상태", interactive=False)

    btn_process.click(
        fn=process_video,
        inputs=[input_video],
        outputs=[output_video, status_text]
    )

if __name__ == "__main__":
    # 로컬 웹 서버 실행 (브라우저 주소: http://localhost:7860)
    demo.launch(server_name="0.0.0.0", port=7860, share=False)
