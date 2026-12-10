from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # pesos preentrenados
model.train(data="data.yaml", epochs=20, imgsz=640, batch=16, patience=20)


model = YOLO("runs/detect/train-5/weights/best.pt")  # revisa la ruta que muestre el entrenamiento
model.export(format="onnx", imgsz=640, opset=12)