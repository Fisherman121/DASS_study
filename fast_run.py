import os
import argparse
import re
import string
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    roc_auc_score, classification_report, log_loss, average_precision_score
)


def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"http\S+", " ", s)
    s = s.translate(str.maketrans('', '', string.punctuation))
    s = re.sub(r"\d+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_specificity(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    specs = {}
    total = cm.sum()
    for idx, cls in enumerate(classes):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = total - (tp + fp + fn)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specs[cls] = specificity
    macro_spec = np.mean(list(specs.values())) if specs else 0.0
    return specs, macro_spec, cm


def evaluate(model_name: str, model, X_train, X_test, y_train, y_test, classes):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    # Probabilities (try/except for models without predict_proba)
    try:
        y_proba = model.predict_proba(X_test)
    except Exception:
        # Fallback: one-hot from predictions
        y_proba = np.zeros((len(y_pred), len(classes)))
        for i, p in enumerate(y_pred):
            y_proba[i, np.where(classes == p)[0][0]] = 1.0

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    specs, macro_spec, cm = compute_specificity(y_test, y_pred, classes)
    # ROC AUC (multiclass one-vs-rest)
    try:
        y_bin = label_binarize(y_test, classes=classes)
        roc = roc_auc_score(y_bin, y_proba, average='macro', multi_class='ovr')
    except Exception:
        roc = np.nan
    # PR AUC
    try:
        y_bin = label_binarize(y_test, classes=classes)
        pr_auc = average_precision_score(y_bin, y_proba, average='macro')
    except Exception:
        pr_auc = np.nan
    # Log loss
    try:
        ll = log_loss(y_test, y_proba)
    except Exception:
        ll = np.nan

    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

    return {
        'model': model_name,
        'accuracy': acc,
        'precision_macro': prec,
        'recall_macro': rec,
        'f1_macro': f1,
        'specificity_macro': macro_spec,
        'roc_auc_macro': roc,
        'pr_auc_macro': pr_auc,
        'log_loss': ll,
        'per_class_specificity': specs,
        'confusion_matrix': cm,
        'classification_report': report,
    }


def cross_validate(model_name: str, model, X, y, classes, folds=5):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    metrics = []
    for train_idx, test_idx in skf.split(X, y):
        res = evaluate(model_name, model, X[train_idx], X[test_idx], y[train_idx], y[test_idx], classes)
        metrics.append(res)
    # Aggregate
    agg = {k: [] for k in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'specificity_macro', 'roc_auc_macro', 'pr_auc_macro', 'log_loss']}
    for m in metrics:
        for k in agg.keys():
            agg[k].append(m[k])
    summary = {f'{k}_mean': np.nanmean(v) for k, v in agg.items()}
    summary.update({f'{k}_std': np.nanstd(v) for k, v in agg.items()})
    summary['model'] = model_name
    return summary, metrics


def main():
    parser = argparse.ArgumentParser(description="Fast Mental Wellbeing Classification")
    parser.add_argument('--data', required=True, help='Path to CSV data file')
    parser.add_argument('--text-column', default=None, help='Single text column name (overrides --text-columns if provided)')
    parser.add_argument('--text-columns', default=None, help='Comma separated list of columns to concatenate as text')
    parser.add_argument('--label-column', default=None, help='Name of the label/target column (auto-detected if None)')
    parser.add_argument('--sample', type=int, default=None, help='Optional limit on number of rows for very quick test')
    parser.add_argument('--no-cv', action='store_true', help='Skip cross-validation (only holdout split)')
    args = parser.parse_args()

    df = pd.read_csv(args.data)

    # Auto-detect columns if not provided
    combined_mode = False
    if args.text_column:
        # Use explicit single column
        pass
    elif args.text_columns:
        provided_cols = [c.strip() for c in args.text_columns.split(',') if c.strip() in df.columns]
        if not provided_cols:
            raise ValueError("None of the specified --text-columns found in dataset.")
        combined_mode = True
    else:
        # Auto-detect questionnaire / symptom columns: those with many spaces, quotes, or containing scale words
        keywords = re.compile(r'(applied|never|sometimes|often|panic|felt|difficult|relax|scared|enthusiastic|worth|meaningless)', re.I)
        candidate_cols = []
        for c in df.columns:
            if df[c].dtype == 'object':
                sample_vals = df[c].dropna().astype(str).head(5)
                joined = ' '.join(sample_vals)
                if keywords.search(joined) or 'felt' in c.lower() or '"' in c:
                    candidate_cols.append(c)
        if candidate_cols:
            provided_cols = candidate_cols
            combined_mode = True
        else:
            # Fallback: choose first object column
            text_candidates = [c for c in df.columns if df[c].dtype == 'object']
            if not text_candidates:
                raise ValueError("No text-like columns detected. Provide --text-column.")
            args.text_column = text_candidates[0]
    if args.label_column is None:
        # Heuristic: last column or a column containing typical label words
        label_candidates = [c for c in df.columns if re.search(r'label|status|class|diagnosis|mental|category', c, re.I)]
        if label_candidates:
            args.label_column = label_candidates[-1]
        else:
            args.label_column = df.columns[-1]

    if combined_mode:
        cols_used = provided_cols + [args.label_column]
        df = df[cols_used].dropna()
        # Build combined text
        df['__combined_text__'] = df[provided_cols].astype(str).agg(' '.join, axis=1)
        working_text_col = '__combined_text__'
    else:
        df = df[[args.text_column, args.label_column]].dropna()
        working_text_col = args.text_column
    if args.sample:
        df = df.sample(n=min(args.sample, len(df)), random_state=42)

    df[working_text_col] = df[working_text_col].astype(str).apply(clean_text)
    # Drop rows where cleaned text became empty to avoid empty TF-IDF vocabulary
    df = df[df[working_text_col].str.len() > 0]
    if df.empty:
        raise ValueError("All rows became empty after cleaning. Adjust preprocessing or specify a different --text-column.")

    X_text = df[working_text_col].values
    y_raw = df[args.label_column].astype(str).values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    classes = np.arange(len(le.classes_))

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1)
    X = vectorizer.fit_transform(X_text)
    X_arr = X.toarray().astype(np.float32)

    # Holdout split for quick metrics
    X_train, X_test, y_train, y_test = train_test_split(X_arr, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        'LogReg': LogisticRegression(max_iter=500, solver='lbfgs', multi_class='auto'),
        'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, random_state=42),
    }

    results = []
    per_model_reports = []
    for name, mdl in models.items():
        res = evaluate(name, mdl, X_train, X_test, y_train, y_test, classes)
        results.append({k: v for k, v in res.items() if k not in ['per_class_specificity', 'confusion_matrix', 'classification_report']})
        per_model_reports.append(res)

    # Cross-validation summaries
    cv_summaries = []
    if not args.no_cv:
        for name, mdl in models.items():
            summary, metrics_list = cross_validate(name, mdl, X_arr, y, classes, folds=5)
            cv_summaries.append(summary)

    out_dir = os.path.join('RESULTS', 'FAST')
    os.makedirs(out_dir, exist_ok=True)

    # Save holdout metrics
    pd.DataFrame(results).to_csv(os.path.join(out_dir, 'holdout_metrics.csv'), index=False)
    if cv_summaries:
        pd.DataFrame(cv_summaries).to_csv(os.path.join(out_dir, 'cv_metrics.csv'), index=False)

    # Detailed per-model info
    detailed_rows = []
    for r in per_model_reports:
        spec_series = pd.Series(r['per_class_specificity'], name='specificity_per_class')
        cm_flat = r['confusion_matrix'].flatten()
        row = {
            'model': r['model'],
            'accuracy': r['accuracy'],
            'f1_macro': r['f1_macro'],
            'specificity_macro': r['specificity_macro'],
            'roc_auc_macro': r['roc_auc_macro'],
            'pr_auc_macro': r['pr_auc_macro'],
            'log_loss': r['log_loss'],
        }
        # Add per-class specificity columns
        for cls, val in r['per_class_specificity'].items():
            row[f'specificity_class_{cls}'] = val
        # confusion matrix cells
        for i, val in enumerate(cm_flat):
            row[f'cm_cell_{i}'] = val
        detailed_rows.append(row)
    pd.DataFrame(detailed_rows).to_csv(os.path.join(out_dir, 'detailed_metrics.csv'), index=False)

    # Classification reports per model (to separate CSVs)
    for r in per_model_reports:
        rep_df = pd.DataFrame(r['classification_report']).T
        rep_df.to_csv(os.path.join(out_dir, f"classification_report_{r['model']}.csv"))

    print("\nFast analysis complete.")
    print(f"Classes detected: {list(le.classes_)}")
    for r in results:
        print(f"{r['model']}: accuracy={r['accuracy']:.4f} f1_macro={r['f1_macro']:.4f} specificity_macro={r['specificity_macro']:.4f}")
    if combined_mode:
        print(f"Text built from columns: {', '.join(provided_cols)}")
    else:
        print(f"Text column used: {working_text_col}")
    print(f"Results saved to {out_dir}")


if __name__ == '__main__':
    main()
