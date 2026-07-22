import sys
import os
# basicsr 라이브러리와 최신 torchvision 호환성 이슈 해결을 위한 패치
import torchvision.transforms.functional as TF
sys.modules['torchvision.transforms.functional_tensor'] = sys.modules.get('torchvision.transforms.functional', TF)

import cv2
import torch
import numpy as np
import gradio as gr
from tqdm import tqdm
from gfpgan import GFPGANer

# 1. GFPGAN 모델 가동 설정
restorer = None

def get_sr_model():
    global restorer
    if restorer is None:
        print("GFPGAN 모델 가중치를 로드 중입니다...")
        model_path = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth'
        # 다운로드가 안되어 있으면 gfpgan이 자동 다운로드 시도합니다
        restorer = GFPGANer(
            model_path=model_path,
            upscale=2,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=None
        )
    return restorer

# 2. 비디오 처리 코어 로직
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

# 3. 세련된 UI/UX 구성 (Custom CSS)
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

/* 애니메이션 그라데이션 배경 */
body, .gradio-container {
    background: linear-gradient(-45deg, #0f172a, #1e1b4b, #312e81, #0f172a) !important;
    background-size: 400% 400% !important;
    animation: gradientBG 15s ease infinite !important;
    font-family: 'Inter', sans-serif !important;
    color: #e2e8f0 !important;
}

@keyframes gradientBG {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* 글래스모피즘(Glassmorphism) 패널 효과 */
.gradio-container .form, .gradio-container .panel {
    background: rgba(255, 255, 255, 0.03) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2) !important;
}

/* 제목 텍스트 스타일링 */
.header-title h1 {
    font-size: 2.8rem !important;
    font-weight: 800 !important;
    background: -webkit-linear-gradient(45deg, #60a5fa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.5rem;
}
.header-subtitle p {
    text-align: center;
    color: #94a3b8 !important;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

/* 세련된 버튼 스타일 및 마이크로 애니메이션 */
button.primary {
    background: linear-gradient(135deg, #6366f1, #a855f7) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
}
button.primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
}

/* 비디오 컴포넌트 둥근 모서리 처리 */
.video-container {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid rgba(255,255,255,0.05) !important;
}
"""

theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="purple",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"]
)

with gr.Blocks(title="AI Detail Refiner", css=custom_css, theme=theme) as demo:
    with gr.Column(elem_classes=["header-title"]):
        gr.Markdown("# ✨ AI Detail Refiner")
    with gr.Column(elem_classes=["header-subtitle"]):
        gr.Markdown("일차적으로 모자이크가 제거된 동영상의 영역을 스마트하게 탐지하여, **마치 원본처럼 생생하고 자연스러운 디테일**을 복원해 줍니다.")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📥 입력 (Input)")
            input_video = gr.Video(label="모자이크가 1차 제거된 동영상 업로드", elem_classes=["video-container"])
            btn_process = gr.Button("🚀 AI 디테일 정밀 복원 시작", variant="primary", size="lg")
        
        with gr.Column():
            gr.Markdown("### 📤 출력 (Output)")
            output_video = gr.Video(label="디테일이 복원된 최종 결과물", elem_classes=["video-container"])
            status_text = gr.Textbox(label="상태 및 진행 상황", interactive=False)

    btn_process.click(
        fn=process_video,
        inputs=[input_video],
        outputs=[output_video, status_text]
    )

if __name__ == "__main__":
    # Render 환경 변수 포트 지원 및 호스트 설정
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", port=port)
