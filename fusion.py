from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

NUM_CLASSES = 14
Path("results/figures").mkdir(parents=True, exist_ok=True)

# Nomes das classes na mesma ordem alfabética da extração
class_dirs = []
for d in Path("dataset/test").iterdir():
    if d.is_dir():
        class_dirs.append(d.name)
class_dirs.sort()

y_val = np.load("features/y_val.npy")
y_test = np.load("features/y_test.npy")
df = pd.read_csv("results/metrics.csv")


def load_probs(model_list, split):
    arrays = []
    for ext, mod in model_list:
        p = np.load(f"probs/{ext}_{mod}_{split}.npy")
        arrays.append(p)
    return np.stack(arrays, axis=0)  # (n_modelos, n_amostras, 14)


def apply_rule(probs_stack, rule):
    if rule == "soma":
        return np.argmax(np.sum(probs_stack, axis=0), axis=1)
    if rule == "media":
        return np.argmax(np.mean(probs_stack, axis=0), axis=1)
    if rule == "produto":
        return np.argmax(np.prod(probs_stack.astype(np.float64), axis=0), axis=1)
    if rule == "maximo":
        return np.argmax(np.max(probs_stack, axis=0), axis=1)
    if rule == "minimo":
        return np.argmax(np.min(probs_stack, axis=0), axis=1)
    if rule == "voto_majoritario":
        votes = np.argmax(probs_stack, axis=2)  # (n_modelos, n_amostras)
        preds = np.zeros(votes.shape[1], dtype=np.int32)
        for i in range(votes.shape[1]):
            preds[i] = np.argmax(np.bincount(votes[:, i], minlength=NUM_CLASSES))
        return preds
    raise ValueError(rule)


def save_confusion_matrix(y_true, y_pred, title, out_path):
    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(im, ax=ax, label="Percentual (%)")

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(class_dirs, rotation=45, ha="right")
    ax.set_yticklabels(class_dirs)
    ax.set_xlabel("Classe Predita")
    ax.set_ylabel("Classe Real")
    ax.set_title(title)

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = cm[i, j]
            color = "white" if val > 50 else "black"
            text = f"{val:.1f}" if val >= 0.05 else "0"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


# Ordena modelos exclusivamente pela acurácia na validação
df_sorted = df.sort_values("val_acc", ascending=False).reset_index(drop=True)
all_models = list(zip(df_sorted["extractor"], df_sorted["model"]))

# Melhor modelo de cada extrator (foco em diversidade)
best_per_ext_df = df_sorted.drop_duplicates(subset="extractor")
best_per_ext = list(zip(best_per_ext_df["extractor"], best_per_ext_df["model"]))

pools = {
    "todos_25": all_models,
    "top_10_val": all_models[:10],
    "top_5_val": all_models[:5],
    "top_3_val": all_models[:3],
    "melhor_por_extrator_5": best_per_ext,
    "sem_dt_20": [(e, m) for e, m in all_models if m != "dt"],
}

rules = ["soma", "media", "produto", "maximo", "minimo", "voto_majoritario"]
rows = []

best_val_acc = -1.0
best_cfg = None
best_test_preds = None

for pool_name, model_list in pools.items():
    val_stack = load_probs(model_list, "val")
    test_stack = load_probs(model_list, "test")

    for rule in rules:
        val_preds = apply_rule(val_stack, rule)
        test_preds = apply_rule(test_stack, rule)

        val_acc = accuracy_score(y_val, val_preds) * 100
        val_f1 = f1_score(y_val, val_preds, average="macro") * 100
        test_acc = accuracy_score(y_test, test_preds) * 100
        test_f1 = f1_score(y_test, test_preds, average="macro") * 100

        rows.append({
            "pool": pool_name,
            "n_models": len(model_list),
            "rule": rule,
            "val_acc": round(val_acc, 2),
            "val_f1": round(val_f1, 2),
            "test_acc": round(test_acc, 2),
            "test_f1": round(test_f1, 2),
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = (pool_name, rule, test_acc, test_f1)
            best_test_preds = test_preds

fusion_df = pd.DataFrame(rows).sort_values("val_acc", ascending=False)
fusion_df.to_csv("results/fusion_metrics.csv", index=False)

print("=== TOP 10 FUSÕES (ordenadas por VAL) ===")
print(fusion_df.head(10).to_string(index=False))

# Melhor modelo individual (escolhido na validação)
best_ind = df_sorted.iloc[0]
ind_ext, ind_mod = best_ind["extractor"], best_ind["model"]
ind_test_preds = np.argmax(np.load(f"probs/{ind_ext}_{ind_mod}_test.npy"), axis=1)

print(f"\nMelhor individual ({ind_ext}+{ind_mod}): Test Acc = {best_ind['test_acc']:.2f}% | F1 = {best_ind['test_f1']:.2f}%")
print(f"Melhor fusão ({best_cfg[0]} | {best_cfg[1]}): Test Acc = {best_cfg[2]:.2f}% | F1 = {best_cfg[3]:.2f}%")

# Gera as matrizes de confusão em percentual
save_confusion_matrix(
    y_test,
    ind_test_preds,
    f"Matriz de Confusão (%) - Melhor Individual ({ind_ext} + {ind_mod})",
    "results/figures/cm_melhor_individual.png",
)
save_confusion_matrix(
    y_test,
    best_test_preds,
    f"Matriz de Confusão (%) - Melhor Fusão ({best_cfg[0]} / {best_cfg[1]})",
    "results/figures/cm_melhor_fusao.png",
)

# Top pares mais confundidos na melhor fusão
cm_raw = confusion_matrix(y_test, best_test_preds)
errors = []
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        if i != j and cm_raw[i, j] > 0:
            errors.append((cm_raw[i, j], class_dirs[i], class_dirs[j]))
errors.sort(reverse=True)

print("\n=== TOP 10 ERROS DA MELHOR FUSÃO (TESTE) ===")
total_err = sum(e[0] for e in errors)
print(f"Total de erros: {total_err} de {len(y_test)} imagens")
for count, real_cls, pred_cls in errors[:10]:
    print(f"  Real: {real_cls:<8} -> Predito: {pred_cls:<8} ({count}x)")
