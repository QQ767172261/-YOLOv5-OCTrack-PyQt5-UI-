使用深度学习中的YOLOv5和OCTrack算法建立识别车辆、行人等多目标的实时检测和跟踪，通过PyQt5设计了简约的系统UI界面

行人车辆多目标实时检测与跟踪系统
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2f48c0512dfa44588b28332831dd0a56.png)

使用深度学习中的YOLOv5和OCTrack算法实现车辆、行人等多目标的实时检测和跟踪，并利用PyQt5设计了简约的系统UI界面。在界面中，您可以选择自己的视频文件进行检测和跟踪，也可以通过电脑自带的摄像头进行实时处理。此外，您还可以更换自己训练的yolov5模型，进行自己数据的跟踪。

步骤和代码示例：

### 1. 安装依赖

确保安装了必要的库：

```bash
pip install ultralytics opencv-python pyqt5 numpy
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/18ecf7f494de428286f3a54ed68c6565.png)

### 2. 准备数据集和模型

假设你已经有了训练好的 YOLOv5 模型，或者使用预训练的模型。

### 3. 实现检测与跟踪

#### 使用 YOLOv5 和 OCTrack

首先，我们需要加载 YOLOv5 模型并设置 OCTrack 跟踪器。

```python
from ultralytics import YOLO
import cv2
import numpy as np
from octrack import OCTrack

# 加载 YOLOv5 模型
model = YOLO('yolov5s.pt')  # 使用预训练的 YOLOv5 模型

# 初始化 OCTrack 跟踪器
tracker = OCTrack(model=model, device='cpu')
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/18c1e17af0f743f8bd1dd8eb9f6980bd.png)

### 4. 实时处理视频流

接下来，编写代码来处理视频流（无论是文件还是摄像头）。

```python
def process_video(video_source):
    cap = cv2.VideoCapture(video_source)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 使用 OCTrack 进行检测和跟踪
        detections = tracker.update(frame)
        
        # 绘制边界框和 ID
        for detection in detections:
            x1, y1, x2, y2, id = detection[:5]
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {int(id)}", (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # 显示帧
        cv2.imshow('Multi-Object Tracking', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# 示例：使用摄像头
process_video(0)  # 0 表示默认摄像头
```

### 5. 构建 GUI 应用程序

使用 PyQt5 构建一个简单的 GUI 应用程序，用于选择视频文件或打开摄像头，并显示检测结果。

```python
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QLabel, QFileDialog, QComboBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
import sys
import cv2

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("行人车辆多目标跟踪系统")
        self.setGeometry(100, 100, 800, 600)

        self.label = QLabel(self)
        self.label.setGeometry(50, 50, 700, 400)

        self.button_video = QPushButton("选择视频文件", self)
        self.button_video.setGeometry(300, 500, 200, 50)
        self.button_video.clicked.connect(self.load_video)

        self.button_camera = QPushButton("打开摄像头", self)
        self.button_camera.setGeometry(300, 560, 200, 50)
        self.button_camera.clicked.connect(self.open_camera)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.setLayout(QVBoxLayout())
        self.layout().addWidget(self.label)
        self.layout().addWidget(self.button_video)
        self.layout().addWidget(self.button_camera)

        self.cap = None
        self.frame = None

    def load_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "Video Files (*.mp4 *.avi)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.timer.start(30)

    def open_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def update_frame(self):
        ret, self.frame = self.cap.read()
        if ret:
            # 处理帧（例如，使用 YOLOv5 和 OCTrack）
            detections = tracker.update(self.frame)
            
            # 绘制边界框和 ID
            for detection in detections:
                x1, y1, x2, y2, id = detection[:5]
                cv2.rectangle(self.frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(self.frame, f"ID: {int(id)}", (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # 将 OpenCV 图像转换为 Qt 格式
            height, width, channel = self.frame.shape
            bytes_per_line = 3 * width
            q_img = QImage(self.frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            self.label.setPixmap(QPixmap.fromImage(q_img))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 6. 运行应用程序

运行上述代码，启动 GUI 应用程序。可通过界面选择视频文件或打开摄像头进行实时处理，并查看检测和跟踪的结果。


