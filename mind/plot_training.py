import csv
import matplotlib.pyplot as plt

LOG_PATH = "C:/Users/legal/Desktop/RecSys/training_log.csv"

epochs, loss, val_loss, val_auc = [], [], [], []
with open(LOG_PATH, newline="") as f:
    for row in csv.DictReader(f):
        epochs.append(int(row["epoch"]))
        loss.append(float(row["loss"]))
        val_loss.append(float(row["val_loss"]))
        val_auc.append(float(row["val_auc"]))

fig, (ax_loss, ax_auc) = plt.subplots(1, 2, figsize=(11, 4.5))

ax_loss.plot(epochs, loss, marker="o", label="train loss")
ax_loss.plot(epochs, val_loss, marker="o", label="val loss")
ax_loss.axhline(0.169, color="gray", linestyle="--", linewidth=1, label="base-rate BCE (~0.169)")
ax_loss.set_xlabel("epoch")
ax_loss.set_ylabel("BCE loss")
ax_loss.set_title("Loss")
ax_loss.legend()

ax_auc.plot(epochs, val_auc, marker="o", color="tab:green", label="val AUC")
ax_auc.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="chance (0.5)")
ax_auc.set_xlabel("epoch")
ax_auc.set_ylabel("AUC")
ax_auc.set_title("Validation AUC")
ax_auc.legend()

fig.tight_layout()
fig.savefig("training_curves.png", dpi=150)
print("saved training_curves.png")
plt.show()
