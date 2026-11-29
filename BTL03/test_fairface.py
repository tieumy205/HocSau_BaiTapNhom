from datasets import load_dataset
print("Dang ket noi FairFace...")
ds = load_dataset(
    "HuggingFaceM4/FairFace",
    "0.25",
    split="train",
    streaming=True
)
print("Da ket noi!")
print("Thong tin dataset:")
print(ds.features)
print("\nDoc 10 nhan du lieu:")
for i, item in enumerate(ds.take(10), start=1):
    print(
        f"Mau {i}: "
        f"Age={item['age']}, "
        f"Gender={item['gender']}"
    )
print("\nHoan tat kiem tra!")
