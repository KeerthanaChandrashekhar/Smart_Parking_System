"""
╔══════════════════════════════════════════════════════════════════════╗
║         OPTIONAL: TRAIN MobileNetV2 ON PKLot DATASET                ║
║                                                                      ║
║  Dataset: PKLot on Kaggle                                            ║
║  URL: https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset
║                                                                      ║
║  Expected folder layout after download + extraction:                 ║
║    data/pklot/                                                       ║
║      train/                                                          ║
║        occupied/  ← images of occupied slots                        ║
║        vacant/    ← images of vacant slots                          ║
║      val/                                                            ║
║        occupied/                                                     ║
║        vacant/                                                       ║
║                                                                      ║
║  Run: python models/train_cnn.py --data data/pklot --epochs 10      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import argparse
import os

def train(data_dir: str, epochs: int, batch_size: int, output: str):
    # Lazy imports so the main system doesn't require TF unless training
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    IMG_SIZE = 224

    # ── Data generators ──────────────────────────────────────────────────────
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        zoom_range=0.15,
        brightness_range=[0.7, 1.3],
        horizontal_flip=True,
        fill_mode='nearest',
    )
    val_gen = ImageDataGenerator(rescale=1./255)

    train_data = train_gen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode='binary',
    )
    val_data = val_gen.flow_from_directory(
        os.path.join(data_dir, 'val'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode='binary',
    )

    print(f"[INFO] Classes: {train_data.class_indices}")
    print(f"[INFO] Train samples: {train_data.samples}  |  Val: {val_data.samples}")

    # ── Model: MobileNetV2 + custom head ─────────────────────────────────────
    base = MobileNetV2(weights='imagenet', include_top=False,
                       input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False   # Phase 1: freeze backbone

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)
    out = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base.input, outputs=out)
    model.compile(optimizer=Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])

    print(f"\n[INFO] Phase 1 — Training classification head ({epochs // 2} epochs)")
    callbacks = [
        ModelCheckpoint(output, save_best_only=True, monitor='val_accuracy', verbose=1),
        EarlyStopping(patience=5, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.5, patience=3),
    ]
    model.fit(train_data, validation_data=val_data,
              epochs=max(1, epochs // 2), callbacks=callbacks)

    # ── Phase 2: Fine-tune top layers ────────────────────────────────────────
    print(f"\n[INFO] Phase 2 — Fine-tuning top 30 backbone layers")
    for layer in base.layers[-30:]:
        layer.trainable = True
    model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(train_data, validation_data=val_data,
              epochs=max(1, epochs // 2), callbacks=callbacks)

    print(f"\n[✓] Model saved → {output}")
    loss, acc = model.evaluate(val_data, verbose=0)
    print(f"[✓] Final val accuracy: {acc*100:.2f}%  |  loss: {loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MobileNetV2 on PKLot")
    parser.add_argument("--data",    default="data/pklot", help="Path to dataset root")
    parser.add_argument("--epochs",  type=int, default=20)
    parser.add_argument("--batch",   type=int, default=32)
    parser.add_argument("--output",  default="models/mobilenet_parking.h5")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    train(args.data, args.epochs, args.batch, args.output)
