# Text Prompt + Super Resolution



## 🔹 프로젝트 구조

```
assets/
    demo.jpg
models/
    swinir.py
utils/
    config.py
    image_process.py
    translate.py
main.py
requirements.txt
Dockerfile
```
---
## 🔹 실행법 (for Local PC)

### ☝️ Requirements 설치

```
pip install -r requirements.txt
```

### ✌️ 실행

```
python main.py
```
---
## 🔹 도커 실행법 (for Docker User)

### ☝️ 도커 이미지 빌드

```
docker build -t selective_sr .
```

### ✌️ 컨테이너 실행

```
docker run --rm --gpus all selective_sr
```

---

## 🔹 결과

번역 결과 예시:

```
KO : "왼쪽에 있는 갈색 강아지 찾아줘"
EN : "Find the brown puppy on the left."
```

예측 결과 예시:

![GroundingDINO 결과](assets/pr2_dino.png)  
![SAM2 결과](assets/pr2_sam2.png)  

---
📄 [Project Details](https://portfolio-unoh.site/project2)  
🛠 Developed by 06unoh 
