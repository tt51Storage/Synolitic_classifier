'''
==========================================================================
Synolitic Graph Neural Network classifiers
==========================================================================

Implements two SGNN classifiers

    * Type B  - with one graph topological descriptor
    * Type C  - with a list of descriptors

Pipeline (per top_k value)
--------------------------
1. Load features 
2. Select top-k features by variance and standard-scale them
3. Train pairwise 2-D SVM classifiers for every feature pair (SGNN only)
4. Build sample-specific synolitic graphs (edge weights = SVM probs)
5. Compute scalar graph descriptors (e.g. weighted density)
6. Implement kNN for the test set graphs (k=1,3,..., len(training set)
6'. Project samples to a 1-D score and implement Fisher classifier
####################################################################
7. Apply Algorithm 1 (Tyukin et al.) to get a rejection threshold
8. Evaluate corrector on held-out portion of the data
9. Sweep over rejection-tolerance Delta and record F1/Recall/Precision


Layout of this module
---------------------
* Section 1: configuration constants
* Section 2: data loading and pickling
* Section 3: feature selection
* Section 4: pairwise SVMs
* Section 5: synolitic graph construction
* Section 6: node features and graph descriptors
* Section 7: projector classes

* Section 10: F1/Recall/Precision sweep over Delta
* Section 11: multiprocessing worker functions
* Section 12: result aggregation helper

The multiprocessing workers (Section 11) take their parameters via
functools.partial in the notebook, so SEED is no longer a hidden global.

Install
-------
    pip install numpy scipy scikit-learn networkx
'''

import os
import sys
import warnings
from itertools import combinations
from time import time
import pickle


import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import (balanced_accuracy_score,accuracy_score, precision_score, recall_score, f1_score)

import torch
import copy
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import  TensorDataset, DataLoader


warnings.filterwarnings("ignore")

try:
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsClassifier
except ImportError:
    sys.exit("pip install scikit-learn")

try:
    import networkx as nx
except ImportError:
    sys.exit("pip install networkx")


# =====================================================================
# 1. Configuration (defaults; the notebook overrides these where required)
# =====================================================================

SVM_KERNEL   = "rbf"
SVM_C        = 1.0
SVM_GAMMA    = "scale"        # = 1 / (n_features * Var(X))
NUM_EPOCHS   = 100

DELTA_VALUES = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95]   # rejection tolerances
TRAIN_FRAC   = 0.75           # corrector train / test split
DEFAULT_INPUT_DIR = "error_features"

DEFAULT_TYPE_A_DESCRIPTORS = ["sum_pos", "sum_neg_abs"]

DEFAULT_TYPE_C_DESCRIPTORS = ["frac_pos","sum_pos", "sum_neg_abs",  "max_abs", "min_abs", "balance_frac"]


# =====================================================================
# 2. Data loading
# =====================================================================

def load_data(input_dir: str, seed: int, train_frac: float = TRAIN_FRAC):
    """
    Used in sgnn_corrector does not need for classifier
    
    Load all_features.npz and split into corrector-train / corrector-test.

    Returns a dict with keys 'train', 'test', 'full_dim'.
    """
    all_path = os.path.join(input_dir, "all_features.npz")
    if not os.path.exists(all_path):
        sys.exit(f"File not found: {all_path}\n"
                 f"Run extract_features_text/tabular() first.")

    data = np.load(all_path, allow_pickle=True)
    features    = data["features"]
    true_labels = data["true_labels"]
    pred_labels = data["predicted_labels"]
    is_error    = data["is_error"]
    texts       = data["texts"]

    N, D = features.shape
    n_err = int(is_error.sum())
    print(f"Loaded {N} samples, {D}-dim features, {n_err} errors "
          f"({n_err/N*100:.1f}%)")

    rng = np.random.RandomState(seed)
    idx = rng.permutation(N)
    n_train = int(N * train_frac)
    tr_idx, te_idx = idx[:n_train], idx[n_train:]

    return {
        "train": {
            "features":    features[tr_idx],
            "is_error":    is_error[tr_idx],
            "true_labels": true_labels[tr_idx],
            "pred_labels": pred_labels[tr_idx],
            "texts":       texts[tr_idx],
        },
        "test": {
            "features":    features[te_idx],
            "is_error":    is_error[te_idx],
            "true_labels": true_labels[te_idx],
            "pred_labels": pred_labels[te_idx],
            "texts":       texts[te_idx],
        },
        "full_dim": D,
    }


def prepare_features(seed: int,
                     train1_idx: np.ndarray,
                     train2_idx: np.array,
                     test_idx:  np.ndarray,
                     data:      np.ndarray,
                     labels:    np.ndarray,
                     input_dir: str = DEFAULT_INPUT_DIR,
                     input_file: str = "",
                     output_dir: str = None):

    """
    Split the all_features.npz into train/test halves and pickle them so
    that the multiprocessing workers can read them without each holding
    a copy of the full array in memory.

    Files written:
        {output_dir}/{input_file}_train_seed{seed}.pkl
        {output_dir}/{input_file}_test_seed{seed}.pkl

    output_dir defaults to ./Output_seed{seed}/
    """
    if output_dir is None:
        output_dir = f"./Output_seed{seed}"
    os.makedirs(output_dir, exist_ok=True)

    # # if train_id[ would not be given
    # indices=np.arange(labels.shape[0])
    # mask = ~np.isin(n, test_idx)
    # train_idx = indices[mask]

    # Split the data
    X_train1, X_train2, X_test = data[train1_idx,:], data[train2_idx,:], data[test_idx,:]
    Y_train1, Y_train2,Y_test = labels[train1_idx], labels[train2_idx],labels[test_idx]

    tr1={}
    tr1["features"]=X_train1
    tr1["true_labels"]=Y_train1
    tr1["kfold_indices"]=train1_idx

    tr2={}
    tr2["features"]=X_train2
    tr2["true_labels"]=Y_train2
    tr2["kfold_indices"]=train2_idx
    
    te={}
    te["features"]=X_test
    te["true_labels"]=Y_test
    te["kfold_indices"]=test_idx

    with open(os.path.join(output_dir, f"{input_file}_FV_train1_seed{seed}.pkl"), "wb") as f:
        pickle.dump(tr1, f)
    with open(os.path.join(output_dir, f"{input_file}_FV_train2_seed{seed}.pkl"), "wb") as f:
        pickle.dump(tr2, f)
    with open(os.path.join(output_dir, f"{input_file}_FV_test_seed{seed}.pkl"),  "wb") as f:
        pickle.dump(te, f)

    print(f"Train, test pickles written to {os.path.abspath(output_dir)}/")


# =====================================================================
# 3. Feature selection
# =====================================================================
def select_top_features(train_features: np.ndarray, k: int):
    """Return (top_k indices by variance, fitted StandardScaler)."""
    variances = np.var(train_features, axis=0)
    print("variances", variances)
    top_idx = np.argsort(-variances)[:k+1]# indices for sorted in descending order [-k:]
    print("top_idx",top_idx)
    # top_idx.reverse()
    # print("top_idx_sorted", top_idx)
    scaler = StandardScaler().fit(train_features[:, top_idx])
    return top_idx, scaler,variances


# =====================================================================
# 4. Pairwise SVM training
# =====================================================================
def train_pairwise_classifiers(features_2d: np.ndarray,
                               labels_binary: np.ndarray,
                               seed: int,
                               classifier_type: str = "svm"):
    """
    Train one classifier per feature pair (i, j).

    Parameters
    ----------
    features_2d     : (N, k) scaled features
    labels_binary   : (N,)   0 = correct, 1 = error
    seed            : RNG seed used by the underlying estimator
    classifier_type : "svm"     -> RBF-kernel SVC with probability=True
                                   (signed decision_function available; suits
                                   compute_graph_descriptors_signed).
                      "logreg"  -> LogisticRegression with class_weight="balanced"
                                   (probability output in [0,1]; suits the
                                   unsigned compute_graph_descriptors).

    Returns
    -------
    clfs  : dict (i, j) -> fitted estimator
    pairs : list of (i, j) tuples
    """
    k = features_2d.shape[1]
    pairs = list(combinations(range(k), 2))
    n_pairs = len(pairs)
    classifier_type = classifier_type.lower()
    if classifier_type not in ("svm", "logreg"):
        raise ValueError(f"classifier_type must be 'svm' or 'logreg', got {classifier_type!r}")

    clfs = {}
    t0 = time()
    for (i, j) in pairs:
        if classifier_type == "svm":
            # class_weight="balanced" matters for imbalanced data (e.g.
            # medicine_qwen3-06b has ~5.5:1 class ratio); without it every
            # pairwise SVM is biased toward the majority class and the
            # signed distances become asymmetric across the boundary.
            clf = SVC(kernel=SVM_KERNEL, C=SVM_C, gamma=SVM_GAMMA,
                      probability=True, class_weight="balanced",
                      random_state=seed)
        else:  # logreg
            clf = LogisticRegression(max_iter=1000,
                                     class_weight="balanced",
                                     random_state=seed)
        clf.fit(features_2d[:, [i, j]], labels_binary)
        clfs[(i, j)] = clf
    print(f"  Done: {n_pairs} {classifier_type.upper()}s in {time()-t0:.1f}s")
    return clfs, pairs


# Backward-compatible alias for code that imports train_pairwise_svms.
def train_pairwise_svms(features_2d, labels_binary, seed):
    return train_pairwise_classifiers(features_2d, labels_binary, seed,
                                      classifier_type="svm")


# =====================================================================
# 5. Synolitic graph construction
# =====================================================================
def build_synolitic_graph(sample_features: np.ndarray,
                          clfs: dict,
                          pairs: list,
                          weight_mode: str = "signed") -> nx.Graph:
    """
    Build one synolitic graph for a single sample.

    Nodes = feature indices 0..k-1; Edges = all pairs.

    weight_mode :
        "signed"   -> edge weight = clf.decision_function(X_2d)[0],
                      oriented so that +ve means "error" class (label 1).
                      Range: any real number.  Use with
                      compute_graph_descriptors_signed.
        "unsigned" -> edge weight = clf.predict_proba(X_2d)[0, 1],
                      i.e. the probability of the "error" class.
                      Range: [0, 1].  Use with compute_graph_descriptors.
    """
    k = len(sample_features)
    G = nx.Graph()
    G.add_nodes_from(range(k))

    for (i, j) in pairs:
        X_2d = sample_features[[i, j]].reshape(1, -1)
        clf  = clfs[(i, j)]

        if weight_mode == "signed":
            # decision_function returns shape (1,); cast to a Python float so
            # the edge weight is a true scalar and not a 1-element ndarray
            # (which silently broke downstream array construction earlier).
            d = float(clf.decision_function(X_2d)[0])
            s = 1.0 if clf.classes_[1] == 1 else -1.0
            G.add_edge(i, j, weight=s * d)
        elif weight_mode == "unsigned":
            # Probability that the pair (x_i, x_j) belongs to the error class.
            # predict_proba returns shape (1, 2); take the column for label 1.
            proba = clf.predict_proba(X_2d)[0]
            idx_one = list(clf.classes_).index(1) if 1 in clf.classes_ else 1
            G.add_edge(i, j, weight=float(proba[idx_one]))
        else:
            raise ValueError(
                f"weight_mode must be 'signed' or 'unsigned', got {weight_mode!r}"
            )
    return G


def build_all_graphs(features_2d: np.ndarray, clfs: dict,
                     pairs: list, weight_mode: str = "signed") -> list:
    """Build synolitic graphs for every sample in features_2d.

    weight_mode : "signed"   -> edge weight = SVM decision_function (real)
                  "unsigned" -> edge weight = predict_proba[:, 1] (in [0,1])
    """
    N, k = features_2d.shape
    return [build_synolitic_graph(features_2d[n], clfs, pairs, weight_mode=weight_mode)
            for n in range(N)]


# =====================================================================
# 6. Node features and graph descriptors
# =====================================================================
def compute_node_features(G: nx.Graph, raw_features: np.ndarray) -> np.ndarray:
    """
    5-D per-node feature vector:
      [original_value, norm_degree, norm_strength, closeness, betweenness]
    Returns shape (k, 5).
    """
    k = G.number_of_nodes()
    nf = np.zeros((k, 5))

    nf[:, 0] = raw_features[:k]                   # original value

    degrees = dict(G.degree())                    # normalised degree
    for i in range(k):
        nf[i, 1] = degrees.get(i, 0) / max(k - 1, 1)

    for i in range(k):                            # normalised strength
        s = sum(d.get("weight", 0) for _, _, d in G.edges(i, data=True))
        nf[i, 2] = s / max(k - 1, 1)

    try:                                          # closeness
        cc = nx.closeness_centrality(G, distance="weight")
        for i in range(k):
            nf[i, 3] = cc.get(i, 0)
    except Exception:
        pass

    try:                                          # betweenness
        bc = nx.betweenness_centrality(G, weight="weight")
        for i in range(k):
            nf[i, 4] = bc.get(i, 0)
    except Exception:
        pass

    return nf


def compute_graph_descriptors(G: nx.Graph,
                              expensive: bool = False) -> dict:
    """
    Scalar graph-level descriptors used by Type B / Type C projectors.

    The genuinely informative descriptors are functions of the EDGE
    WEIGHT DISTRIBUTION (the topology itself is fixed - every synolitic
    graph is complete).  We provide a menu:

        weighted_density   mean(|w - 0.5|)        deviation from neutral
        mean_weight        mean(w)                tendency toward error
        std_weight         std(w)                 spread
        skewness           scipy.stats.skew(w)    asymmetry
        entropy            Shannon entropy        distributional shape
                           (10 bins on [0, 1])    information-theoretic
        frac_high          mean(w > 0.5)          majority-vote rate
        max_weight         max(w)                 worst single edge
        spectral_radius*   largest |eig(A)|       dominant graph mode
                           of weighted adjacency

    (* spectral_radius requires an O(k^3) eigendecomposition per sample
    and is computed only when expensive=True.)

    Two further descriptors are returned for traceability but are
    constants on a complete graph and must NOT be used as features:

        global_efficiency  always = 1.0           (every pair adjacent)
        transitivity       always = 1.0           (every triangle exists)

    Choosing a Type B (1-D) descriptor:
        Pretty much any of the eight informative scalars will work.
        weighted_density is the original choice; entropy, frac_high and
        skewness are good alternatives that capture different aspects of
        the weight distribution and tend to be useful when the SVM
        outputs are bimodal or skewed.
    """
    weights = np.array([d["weight"] for _, _, d in G.edges(data=True)])
    n_edges = len(weights)

    if n_edges == 0:
        return {
            "weighted_density": 0.0, "mean_weight": 0.5, "std_weight": 0.0,
            "skewness": 0.0, "entropy": 0.0, "frac_high": 0.0,
            "max_weight": 0.5, "spectral_radius": 0.0,
            "global_efficiency": 0.0, "transitivity": 0.0,
        }

    # --- weight-distribution descriptors (cheap) ---------------------
    weighted_density =  float(np.mean(np.abs(weights - 0.5)))## float(np.mean(weights)) ##signed sum of weights 
    mean_weight      = float(np.mean(weights))
    std_weight       = float(np.std(weights))

    skewness = float(stats.skew(weights)) if n_edges > 2 else 0.0

    # Shannon entropy of weights binned on [0, 1]
    hist, _ = np.histogram(weights, bins=10, range=(0.0, 1.0))
    total = hist.sum()
    if total > 0:
        p = hist[hist > 0] / total
        entropy = float(-np.sum(p * np.log(p)))
    else:
        entropy = 0.0

    frac_high  = float(np.mean(weights > 0.5))
    max_weight = float(np.max(weights))

    # --- spectral descriptor (optional, expensive) -------------------
    if expensive:
        try:
            A = nx.to_numpy_array(G, weight="weight")
            eigvals = np.linalg.eigvalsh(A)             # symmetric A
            spectral_radius = float(np.max(np.abs(eigvals)))
        except Exception:
            spectral_radius = 0.0
    else:
        spectral_radius = 0.0

    # --- constants on complete graphs (kept only for traceability) ---
    try:
        eff = nx.global_efficiency(G)
    except Exception:
        eff = 0.0
    try:
        trans = nx.transitivity(G)
    except Exception:
        trans = 0.0

    return {
        "weighted_density":    weighted_density,
        "mean_weight":         mean_weight,
        "std_weight":          std_weight,
        "skewness":            skewness,
        "entropy":             entropy,
        "frac_high":           frac_high,
        "max_weight":          max_weight,
        "spectral_radius":     spectral_radius,
        "global_efficiency":   eff,         # = 1.0 always for complete graphs
        "transitivity":        trans,       # = 1.0 always for complete graphs
    }

def compute_graph_descriptors_signed(G: nx.Graph,
                              expensive: bool = False) -> dict:
    """
    Scalar graph-level descriptors used by Type A / Type B / Type C projectors.

    "frac_pos":   0.0,
    "sum_pos":  0.0, 
    "sum_neg_abs": 0.0,                
    "mean":  0.0, 
    "std":  0.0, 
    "skew":0.0, 
    "max": 0.0, 
    "min":0.0,
    "max_abs": 0.0, 
    "min_abs": 0.0, 
    "pos_strength_mean": 0.0, 
    "pos_strength_std":0.0, 
    "neg_strength_mean": 0.0, 
    "neg_strength_std":0.0, 
    "balance_frac":0.0,  
    "signL_eig":[]*

    (* spectral_radius requires an O(k^3) eigendecomposition per sample
    and is computed only when expensive=True.)

    Type A (2-D) descriptor: "sum_pos" and  "sum_neg_abs"
    Type B (1-D) descriptor: "frac_pos" or "balance_frac"
    """

    """W: (n,n) symmetric signed weighted adjacency. Returns a descriptor dict."""
    # Build the proper (n, n) signed adjacency matrix.  The previous version
    # constructed W = np.array(list(nx.get_edge_attributes(G,'weight').values()))
    # which is a 1-D vector of edge weights, NOT an (n,n) matrix; applying
    # np.triu_indices_from to it returned an empty index set, the function
    # bailed out via `if len(w)==0`, and every graph silently got the
    # all-zero descriptor dict -- which is why every Type A/B/C feature
    # vector was identically zero and the downstream classifiers degenerated
    # (kNN -> NaN from 0/0; MLP -> predict-one-class, balanced acc 0.5,
    # precision/recall/F1 = 0).
    W = nx.to_numpy_array(G, weight='weight')

    iu = np.triu_indices_from(W, k=1)
    w  = W[iu]                                   # edge weights, upper triangle
    if len(w)==0:
        return {"frac_pos":   0.0, "sum_pos":  0.0,  "sum_neg_abs": 0.0,
                "mean":  0.0, "std":  0.0, "skew":0.0, "max": 0.0, "min":0.0,
                "max_abs": 0.0, "min_abs": 0.0, "pos_strength_mean": 0.0, "pos_strength_std":0.0, 
                "neg_strength_mean": 0.0, "neg_strength_std":0.0, "balance_frac":0.0,  "signL_eig":[]
               }

    pos, neg = w[w > 0], w[w < 0]

    d = {
        "frac_pos":      pos.size / max(w.size, 1),
        "sum_pos":       pos.sum(),
        "sum_neg_abs":   np.abs(neg).sum(),
        "mean":          w.mean(),
        "std":           w.std(),
        "skew":          ((w - w.mean())**3).mean() / (w.std()**3 + 1e-12),
        "max":           w.max(),
        "min":           w.min(),        
        "max_abs":        np.max(np.abs(w)),
        "min_abs":        np.min(np.abs(w)),
    }

    # node strengths split by sign
    pos_strength = np.where(W > 0, W, 0).sum(1)
    neg_strength = np.where(W < 0, -W, 0).sum(1)
    d["pos_strength_mean"], d["pos_strength_std"] = pos_strength.mean(), pos_strength.std()
    d["neg_strength_mean"], d["neg_strength_std"] = neg_strength.mean(), neg_strength.std()

    # structural balance: fraction of sign-balanced triangles
    S = np.sign(W)
    bal = tot = 0
    n = W.shape[0]
    for i, j, k in combinations(range(n), 3):
        if S[i,j] and S[i,k] and S[j,k]:
            tot += 1
            bal += (S[i,j] * S[i,k] * S[j,k] > 0)
    d["balance_frac"] = bal / tot if tot else 0.0

    # signed Laplacian spectrum (top-k eigenvalues)
    Dbar = np.diag(np.abs(W).sum(1))
    eig  = np.sort(np.linalg.eigvalsh(Dbar - W))
    d["signL_eig"]=[]
    for r in range(min(3, n)):
        d["signL_eig"].append(eig[r])

    # --- alternative  -  spectral descriptor (optional, expensive) -------------------
    """
    if expensive:
        try:
            A = nx.to_numpy_array(G, weight="weight")
            eigvals = np.linalg.eigvalsh(A)             # symmetric A
            spectral_radius = float(np.max(np.abs(eigvals)))
        except Exception:
            spectral_radius = 0.0
    else:
        spectral_radius = 0.0
    d["spectral_radius"]=spectral_radius
    """

    return d
#===========================================================

def process_graphs(graphs, features_2d, label, weight_mode: str = "signed",
                   expensive_descriptors: bool = False):
    """Compute node features and scalar descriptors for a list of graphs.

    weight_mode "signed"   uses compute_graph_descriptors_signed (frac_pos,
                           sum_pos, balance_frac, ...).
    weight_mode "unsigned" uses compute_graph_descriptors (weighted_density,
                           mean_weight, skewness, ...).
    """
    desc_fn = (compute_graph_descriptors_signed if weight_mode == "signed"
               else compute_graph_descriptors)
    node_feats, descriptors = [], []
    for i, G in enumerate(graphs):
        node_feats.append(compute_node_features(G, features_2d[i]))
        descriptors.append(desc_fn(G, expensive=expensive_descriptors))
    return node_feats, descriptors



# =====================================================================
# 7. Projectors (kNN, Fisher)
# =====================================================================

def kNN_validation(X_tr: np.ndarray, Y_tr: np.array, X_te: np.ndarray, Y_te:np.array):
    """ get kNN distances. Returns np array of classes for odd ks (starting from 1), even ks are -1 (0 is the class of X_te)"""
    results={}
    kNN_classes=np.ones((Y_te.shape[0],Y_tr.shape[0]+1))*(-1)
    if len(X_te.shape)==1:
        oneD=True
    else:
        oneD=False
    for te_idx in range(Y_te.shape[0]):
        kNN_classes[te_idx, 0]=Y_te[te_idx]
        if oneD:
            dist_nn = (X_tr-X_te[te_idx])**2 # calculate all squared distances for TypeB
        else:
            dist_nn = np.sum((X_tr-X_te[te_idx,:])**2, axis=1) # calculate all squared distances for TypeC
        sort_dist_nn_idx=np.argsort(dist_nn) #sort ascending
        Y_tr_sorted=Y_tr[sort_dist_nn_idx]
        #fill-in kNN result for all odd k-s
        for k in range(1, Y_tr.shape[0]+1, 2):  # 1,3,5,... Y_tr[0]
            count_ones = np.count_nonzero(Y_tr_sorted[:k] == 1)
            if count_ones>k/2:
                kNN_classes[te_idx,k]=1
            else:
                kNN_classes[te_idx,k]=0
    results["classifier_kNN"]=kNN_classes
    results["Accuracy_kNN"]=np.ones((1,Y_tr.shape[0]+1))*(-1)
    results["Precision_kNN"]=np.ones((1,Y_tr.shape[0]+1))*(-1)
    results["Recall_kNN"]=np.ones((1,Y_tr.shape[0]+1))*(-1)
    results["F1_kNN"]=np.ones((1,Y_tr.shape[0]+1))*(-1)

    for k in range(1, Y_tr.shape[0]+1, 2):  # 1,3,5,... Y_tr[0]
        TP_TN=np.sum(kNN_classes[:,0]==kNN_classes[:,k])
        TP=np.sum(kNN_classes[:,0]*kNN_classes[:,k]>0)
        TP_FP=np.sum(kNN_classes[:,k]>0)
        TP_FN=np.sum(kNN_classes[:,0]>0)
        
        
        results["Precision_kNN"][0,k]=TP/TP_FP
        results["Recall_kNN"][0,k]=TP/TP_FN
        results["Accuracy_kNN"][0,k]=(TP/TP_FN+TP/TP_FP)/2#blalnced accuracy (precision+recall)/2#TP_TN/Y_tr.shape[0]
        results["F1_kNN"][0,k]=2*TP/(TP_FP+TP_FN)
        
    return results

#----------------------------------------------------------------------


#----------------------------------------------------------------------
class ProjectorTypeB:
    """Type B: scalar graph topological descriptor (e.g. weighted_density)."""
    def __init__(self, descriptor_name="weighted_density"):
        if not isinstance(descriptor_name, str):
            raise TypeError(
                "ProjectorTypeB: descriptor_name must be a single string "
                f"(got {type(descriptor_name).__name__}: {descriptor_name!r}). "
                "Type B is a 1-D projector; for a multi-descriptor projector "
                "use ProjectorMultiDescriptor."
            )
        self.descriptor_name = descriptor_name
    def fit(self, graphs_pos, graphs_neg):
        pass                                       # parameter-free
    def project(self, graph_descriptors: dict) -> float:
        return graph_descriptors[self.descriptor_name]
    def project_batch(self, all_descriptors: list) -> np.ndarray:
        return np.array([d[self.descriptor_name] for d in all_descriptors])


class ProjectorMultiDescriptor:
    """
    Type C / Type 3D projector.

    Fisher linear discriminant on a vector of NAMED graph-level
    descriptors (any subset of compute_graph_descriptors()'s keys).

    Why "3D"?
    ---------
    A naive 5-D version would stack all five descriptors originally
    returned by compute_graph_descriptors:
        weighted_density, mean_weight, std_weight,
        global_efficiency, transitivity.
    But on a complete (synolitic) graph the last two are identically
    1.0 for every sample - the within-class scatter S_w is therefore
    singular along those directions and Fisher becomes ill-defined.
    Dropping them leaves the 3-D default
        weighted_density, mean_weight, std_weight
    declared in DEFAULT_TYPE_C_DESCRIPTORS at the top of this module.

    You can experiment with other 3-D / 4-D combinations from the
    expanded menu (entropy, skewness, frac_high, max_weight,
    spectral_radius), e.g.

        ProjectorMultiDescriptor(["weighted_density", "entropy", "frac_high"])
        ProjectorMultiDescriptor(["mean_weight", "std_weight",
                                  "skewness",     "max_weight"])

    Auto-pruning
    ------------
    With auto_prune=True the projector inspects the training descriptors
    at fit() time and silently drops any descriptor whose std is below
    `prune_threshold` (default 1e-8).  This is the recommended way to
    handle the global_efficiency / transitivity pair (always exactly 1.0
    on a complete graph) and any other descriptor that turns out to be
    near-constant on a given dataset.  After fitting:

        proj.kept_names    -> descriptors actually used
        proj.pruned_names  -> descriptors dropped by auto-prune
    """
    def __init__(self, descriptor_names=None,
                 auto_prune: bool = False,
                 prune_threshold: float = 1e-8,
                 fixed_kept_names=None):
        if descriptor_names is None:
            descriptor_names = list(DEFAULT_TYPE_C_DESCRIPTORS)

        # Accept a single string the obvious way.  Without this,
        #   ProjectorMultiDescriptor("balance_frac")
        # would iterate the string character-by-character and store
        # ['b','a','l','a','n','c','e','_','f','r','a','c'] as the
        # descriptor names -- which then either crashes in _stack with
        # KeyError: 'b' or, if the exception is swallowed by a
        # multiprocessing pool, leaves the worker's score arrays full
        # of zeros.  Per-character validation below can't detect this
        # because each character IS a str, so we have to catch the
        # bare-string case explicitly here.
        if isinstance(descriptor_names, str):
            descriptor_names = [descriptor_names]

        # Defensive unwrapping: catches the common mistake of passing a
        # tuple/list with a stray trailing comma, e.g.
        #     DESCRIPTOR_A_LIST = ["sum_pos", "sum_neg_abs"],
        # which is a 1-element tuple containing a list, not a list of names.
        # Without this guard, the bad input only fails much later in
        # _stack() with an opaque "unhashable type: 'list'" error.
        if (len(descriptor_names) == 1
                and isinstance(descriptor_names[0], (list, tuple))):
            warnings.warn(
                "ProjectorMultiDescriptor: descriptor_names looks like a "
                "single-element container wrapping a list "
                f"({descriptor_names!r}); unwrapping. Check for a stray "
                "trailing comma at the call site."
            )
            descriptor_names = list(descriptor_names[0])

        # Validate: every name must be a hashable scalar (str) so it can
        # be used as a dict key on the per-graph descriptor dicts.
        bad = [n for n in descriptor_names if not isinstance(n, str)]
        if bad:
            raise TypeError(
                "ProjectorMultiDescriptor: descriptor_names must be an "
                "iterable of strings; got non-string entries: "
                f"{bad!r} (full input: {descriptor_names!r})"
            )

        self.descriptor_names = list(descriptor_names)
        self.auto_prune       = auto_prune
        self.prune_threshold  = prune_threshold

        # When `fixed_kept_names` is provided, fit() will SKIP auto-prune
        # entirely and use this list as the kept set.  This is how the
        # Type C feature selection is unified across folds: run fold 0
        # with auto_prune=True, read off proj.kept_names, then pass it
        # as fixed_kept_names to folds 1..K-1.  Result: every fold uses
        # the same descriptor set, the per-top_k result arrays line up,
        # and downstream aggregation (combined_results / split_types)
        # no longer hits the "3 metrics here, 6 there" mismatch.
        if fixed_kept_names is not None:
            fixed = list(fixed_kept_names)
            unknown = [n for n in fixed if n not in self.descriptor_names]
            if unknown:
                raise ValueError(
                    "ProjectorMultiDescriptor: fixed_kept_names contains "
                    f"entries not in descriptor_names: {unknown!r}. "
                    "Pass them through descriptor_names as well, or use a "
                    "compatible list."
                )
            self.fixed_kept_names = fixed
        else:
            self.fixed_kept_names = None

        self.kept_names       = None     # set in fit()
        self.pruned_names     = None
        self.w                = None
        self.Lambdas          = None

    def _stack(self, descriptors, names=None):
        if names is None:
            names = self.kept_names if self.kept_names is not None \
                                     else self.descriptor_names
        return np.array([[d[n] for n in names] for d in descriptors])

    def _select_kept(self, descriptors_all):
        """Decide which descriptor names survive auto-pruning."""
        if not self.auto_prune:
            return list(self.descriptor_names), []

        stds = {
            n: float(np.std([d[n] for d in descriptors_all])) 
            for n in self.descriptor_names
        }
        kept   = [n for n in self.descriptor_names
                  if stds[n] >  self.prune_threshold]
        pruned = [n for n in self.descriptor_names
                  if stds[n] <= self.prune_threshold]

        if not kept:
            # degenerate fallback: keep the single highest-std descriptor
            best = max(stds, key=stds.get)
            kept   = [best]
            pruned = [n for n in self.descriptor_names if n != best]
            warnings.warn(
                f"ProjectorMultiDescriptor: all descriptors below "
                f"prune_threshold={self.prune_threshold:g}; "
                f"falling back to {best!r}"
            )
        return kept, pruned

    def fit(self, descriptors:dict):
        if self.fixed_kept_names is not None:
            # Externally-provided set (e.g. from fold 0).  Skip auto-prune.
            self.kept_names = list(self.fixed_kept_names)
            self.pruned_names = [n for n in self.descriptor_names
                                 if n not in self.kept_names]
        else:
            self.kept_names, self.pruned_names = self._select_kept(descriptors)

    def project(self, all_descriptors):
        return self._stack(all_descriptors, self.kept_names) 
        
    def project_batch(self, all_descriptors):
        return self._stack(all_descriptors, self.kept_names) #@ self.w



def evaluate_corrector_v2(scores: np.ndarray, is_error: np.ndarray,
                          threshold: float):
    """
    Same as evaluate_corrector but additionally reports the conditional F1
    score combining recall_correct (= P(accept|correct), aka recall1) and
    cond_precision (fraction of accepted samples that are correct, aka
    recall2).
    """
    rejected = scores <= threshold
    accepted = ~rejected
    n     = len(scores)
    n_err = is_error.sum()
    n_ok  = n - n_err

    if n_err > 0:
        errors_rejected = (rejected & is_error).sum()      # corrector TN
        errors_accepted = (accepted & is_error).sum()      # corrector FP
        recall_errors   = errors_rejected / n_err
    else:
        errors_rejected = errors_accepted = 0
        recall_errors = float("nan")

    if n_ok > 0:
        correct_accepted = (accepted & ~is_error).sum()    # corrector TP
        correct_rejected = (rejected & ~is_error).sum()    # corrector FN
        recall_correct   = correct_accepted / n_ok         # cond. recall1
    else:
        correct_accepted = correct_rejected = 0
        recall_correct = float("nan")

    n_accepted = accepted.sum()
    if n_accepted > 0:
        cond_precision   = correct_accepted / n_accepted   # cond. precision
        frac_fp_accepted = errors_accepted / n_accepted
    else:
        cond_precision = frac_fp_accepted = float("nan")

    cond_F1_score = (2 * cond_precision * recall_correct
                     / (cond_precision + recall_correct))

    prop_fp_accepted = errors_accepted / n_err if n_err > 0 else float("nan")

    return {
        "n_total": n, "n_errors": int(n_err), "n_correct": int(n_ok),
        "n_accepted": int(n_accepted), "n_rejected": int(rejected.sum()),
        "errors_rejected": int(errors_rejected),
        "errors_accepted": int(errors_accepted),
        "correct_accepted": int(correct_accepted),
        "correct_rejected": int(correct_rejected),
        "recall_errors":   recall_errors,
        "recall_correct":  recall_correct,
        "cond_precision":  cond_precision,
        "prop_fp_accepted": prop_fp_accepted,
        "cond_F1_score":   cond_F1_score,
    }


# =====================================================================
# 10. Sweep F1/Recall/Precision over Delta
# =====================================================================
def analyse_F1_by_Deltas(scores, delta_values=None):
    """
    Lightweight sweep: returns only F1@0.9, F1_max, F1_min, best_delta.
    Kept for backwards compatibility.
    """
    if delta_values is None:
        delta_values = DELTA_VALUES
    s_pos, s_neg, te_scores, te_err = scores

    F1_90, max_F1, min_F1, best_Delta = 0.0, 0.0, 1.0, 0.0
    for delta in delta_values:
        bounds = build_corrector(s_pos, s_neg, delta)
        ev     = evaluate_corrector_v2(te_scores, te_err, bounds["threshold"])
        if delta == 0.9:
            F1_90 = ev["cond_F1_score"]
        if max_F1 < ev["cond_F1_score"]:
            max_F1 = ev["cond_F1_score"]
            best_Delta = delta
        min_F1 = min(min_F1, ev["cond_F1_score"])

    return {
        "F1_by_features_90":   F1_90,
        "F1_max_by_features":  max_F1,
        "F1_min_by_features":  min_F1,
        "best_Deltas":         best_Delta,
    }


def analyse_F1_by_Deltas_v2(scores, delta_values=None):
    """
    Full sweep: records F1, recall_correct and cond_precision at every
    Delta in {0.7, 0.75, 0.8, 0.85, 0.9, 0.95}, plus min/max F1 and the
    best Delta.
    """
    if delta_values is None:
        delta_values = DELTA_VALUES
    s_pos, s_neg, te_scores, te_err = scores

    F1   = {0.7: 0.0, 0.75: 0.0, 0.8: 0.0, 0.85: 0.0, 0.9: 0.0, 0.95: 0.0}
    Rc   = dict(F1)
    Pr   = dict(F1)
    max_F1, min_F1, best_Delta = 0.0, 1.0, 0.0

    for delta in delta_values:
        bounds = build_corrector(s_pos, s_neg, delta)
        ev     = evaluate_corrector_v2(te_scores, te_err, bounds["threshold"])
        if delta in F1:
            F1[delta] = ev["cond_F1_score"]
            Rc[delta] = ev["recall_correct"]
            Pr[delta] = ev["cond_precision"]
        if max_F1 < ev["cond_F1_score"]:
            max_F1 = ev["cond_F1_score"]; best_Delta = delta
        min_F1 = min(min_F1, ev["cond_F1_score"])

    out = {
        "F1_by_features_70":  F1[0.7],   "F1_by_features_75":  F1[0.75],
        "F1_by_features_80":  F1[0.8],   "F1_by_features_85":  F1[0.85],
        "F1_by_features_90":  F1[0.9],   "F1_by_features_95":  F1[0.95],
        "F1_max_by_features": max_F1,    "F1_min_by_features": min_F1,
        "Recall_by_features_70": Rc[0.7],   "Recall_by_features_75": Rc[0.75],
        "Recall_by_features_80": Rc[0.8],   "Recall_by_features_85": Rc[0.85],
        "Recall_by_features_90": Rc[0.9],   "Recall_by_features_95": Rc[0.95],
        "Prec_by_features_70":   Pr[0.7],   "Prec_by_features_75":   Pr[0.75],
        "Prec_by_features_80":   Pr[0.8],   "Prec_by_features_85":   Pr[0.85],
        "Prec_by_features_90":   Pr[0.9],   "Prec_by_features_95":   Pr[0.95],
        "best_Deltas":          best_Delta,
    }
    return out


# =====================================================================
# 11. Multiprocessing worker functions
# =====================================================================
# These two functions are the ones passed to mp.Pool().map.  They take
# `top_k` as their *only* positional argument (so they fit the .map API)
# and read `seed` / `input_dir` from keyword arguments bound via
# functools.partial in the notebook.
#
# Each worker:
#   1. unpickles the train/test feature dicts written by prepare_features
#   2. selects top_k features and standardises them
#   3. either trains pairwise SVMs + builds graphs (SGNN) or projects
#      with Fisher discriminant directly
#   4. sweeps Delta and returns a dict of summary metrics for that top_k
# =====================================================================
def _empty_proj_record(top_k: int ) -> dict:
    """The empty record updated by every worker before returning."""
    return {
        "top_k":               top_k,
        # "F1_by_features_70":   0.0, "F1_by_features_75":   0.0,
        # "F1_by_features_80":   0.0, "F1_by_features_85":   0.0,
        # "F1_by_features_90":   0.0, "F1_by_features_95":   0.0,
        # "F1_max_by_features":  0.0, "F1_min_by_features":  0.0,
        # "Lambda_max":          0.0, "Lambda_min":          0.0,
        # "best_Deltas":         0.0,
    }


def _load_pickled_features_labels(seed: int, output_dir: str = None, input_file: str = ""):
    if output_dir is None:
        output_dir = f"./Output_seed{seed}"
    # tr["features"]=X_train
    # tr["true_labels"]=Y_train
    # tr["kfold_indices"]=train_index
    with open(os.path.join(output_dir, f"{input_file}_FV_train1_seed{seed}.pkl"), "rb") as f:
        tr1 = pickle.load(f)
    with open(os.path.join(output_dir, f"{input_file}_FV_train2_seed{seed}.pkl"), "rb") as f:
        tr2 = pickle.load(f)
    with open(os.path.join(output_dir, f"{input_file}_FV_test_seed{seed}.pkl"),  "rb") as f:
        te = pickle.load(f)
    return tr1, tr2, te


# -----------------------------------------------------------------------------
# Building MLP classifier
# -----------------------------------------------------------------------------
class MLPClass(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------------------------------------------------
# Reference early-stopping helper (drop if you already define EarlyStopping).
# Must expose __call__(val_loss, model) -> bool and store .best_weights.
# -----------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_weights = None

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_weights = copy.deepcopy(model.state_dict())
            return False
        self.counter += 1
        return self.counter >= self.patience


# -----------------------------------------------------------------------------
# MLP validation -- the analogue of kNN_validation.
# Trains on (tr_scores, tr_labels), evaluates on (te_scores, te_labels),
# returns {Accuracy_MLP, Precision_MLP, Recall_MLP, F1_MLP}.
# Works for 1-D scalar projections (Type B) and multi-D ones (Type C).
# -----------------------------------------------------------------------------
def MLP_validation(tr_scores, tr_labels, te_scores, te_labels,
                   seed=0,
                   hidden_size=128,
                   num_epochs=200,
                   batch_size=32,
                   lr=1e-3,
                   val_frac=0.2,
                   patience=5,
                   min_delta=1e-4,
                   device=None,
                   class_weight: str = "balanced"):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ---- shape / dtype handling (accept 1-D or 2-D score arrays) ----
    X   = np.asarray(tr_scores, dtype=np.float32)
    Xte = np.asarray(te_scores, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Xte.ndim == 1:
        Xte = Xte.reshape(-1, 1)
    y   = np.asarray(tr_labels).astype(np.int64)
    yte = np.asarray(te_labels).astype(np.int64)

    input_size  = X.shape[1]
    num_classes = int(np.unique(y).size)

    # ---- size the hidden layer to the input -------------------------
    # The previous unconditional hidden_size=128 created ~17k parameters
    # for a 1-D Type B input; combined with class imbalance the network
    # collapsed to predicting the majority class (balanced accuracy 0.5,
    # P/R/F1 = 0).  Cap the hidden width at 16 * input_size for very
    # low-dimensional inputs.
    effective_hidden = max(8, min(hidden_size, input_size * 16))

    # ---- stratified train/val split (guarantees both classes in val) -
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=val_frac, random_state=seed, stratify=y
    )

    # ---- z-normalisation: fit on the TRAIN split, apply to val & test
    # Floor the std at 1e-4 (not 1e-8) so a near-constant feature does
    # not blow up to 1e+8-scale "z-scores"; the loss becomes unlearnable
    # in that regime.
    mean  = X_tr.mean(axis=0)
    std   = X_tr.std(axis=0)
    std   = np.where(std < 1e-4, 1.0, std)
    X_tr  = (X_tr  - mean) / std
    X_val = (X_val - mean) / std
    Xte_z = (Xte   - mean) / std

    # ---- class-balanced cross-entropy ------------------------------
    # The Qwen/medgemma error-correction datasets are heavily imbalanced
    # (~5.5:1 here).  Without class weights, the MLP minimises CE by
    # predicting the majority class for every input.
    if class_weight == "balanced":
        counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
        # sklearn convention:  w_c = N / (n_classes * count_c)
        w = len(y_tr) / (num_classes * np.maximum(counts, 1))
        weight_tensor = torch.tensor(w, dtype=torch.float32, device=device)
    else:
        weight_tensor = None

    # ---- datasets / loaders -----------------------------------------
    torch.manual_seed(seed)
    train_ds = TensorDataset(torch.from_numpy(X_tr),  torch.from_numpy(y_tr))
    val_ds   = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    # ---- model / loss / optimiser ------------------------------------
    model     = MLPClass(input_size=input_size,
                         hidden_size=effective_hidden,
                         num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    early_stopper = EarlyStopping(patience=patience, min_delta=min_delta)

    # ---- training loop -----------------------------------------------
    for epoch in range(num_epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
        average_val_loss = val_loss / len(val_loader.dataset)

        if early_stopper(average_val_loss, model):
            if early_stopper.best_weights is not None:
                model.load_state_dict(early_stopper.best_weights)
            break

    # ---- evaluate on the test set ------------------------------------
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(Xte_z).to(device))
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()

    avg = "binary" if num_classes == 2 else "macro"
    return {
        "Accuracy_MLP":  balanced_accuracy_score(yte, y_pred),
        "Precision_MLP": precision_score(yte, y_pred, average=avg, zero_division=0),
        "Recall_MLP":    recall_score(yte, y_pred, average=avg, zero_division=0),
        "F1_MLP":        f1_score(yte, y_pred, average=avg, zero_division=0),
    }



# =====================================================================
# 12. Multiprocessing partial functions
# =====================================================================

def process_SGNN_max_features_Mcpu( top_k: int,
                                    seed: int,
                                    output_dir: str = None,
                                    input_file: str = "",
                                    descriptor_a_list=None,
                                    descriptor_b: str = "balance_frac",
                                    descriptor_c_list=None,
                                    auto_prune_typeC: bool = False,
                                    prune_threshold: float = 1e-8,
                                    expensive_descriptors: bool = False,
                                    classifier_type: str = "svm",
                                    weight_mode: str = "signed",
                                    fixed_kept_names_typeC=None):
    """
    Worker for both SGNN-based correctors.

    classifier_type        : "svm"     -> RBF SVC (decision_function/signed)
                             "logreg"  -> LogisticRegression (probability/unsigned)
    weight_mode            : "signed"  -> edges = decision_function (any real);
                                          uses compute_graph_descriptors_signed
                                          (sum_pos, sum_neg_abs, balance_frac, ...).
                             "unsigned" -> edges = predict_proba (in [0,1]);
                                          uses compute_graph_descriptors
                                          (weighted_density, skewness, ...).
    fixed_kept_names_typeC : if not None, the Type C projector skips auto-prune
                             and uses this exact descriptor list.  Pass the
                             kept_names from fold 0 to unify the surviving
                             descriptor set across all folds (so e.g. folds
                             0-2 don't end up with 3 metrics while folds 3-9
                             carry 6).
    """
    if descriptor_a_list is None:
        descriptor_a_list = list(DEFAULT_TYPE_A_DESCRIPTORS)
    if descriptor_c_list is None:
        descriptor_c_list = list(DEFAULT_TYPE_C_DESCRIPTORS)

    print("top_k", top_k)
    tr1, tr2, te = _load_pickled_features_labels(seed, output_dir, input_file)


    proj = {
        "top_k":                     [],
        "TypeA_Accuracy_kNN":        [],
        "TypeA_Precision_kNN":       [],
        "TypeA_Recall_kNN":          [],
        "TypeA_F1_kNN":              [],
        "TypeB_Accuracy_kNN":        [],
        "TypeB_Precision_kNN":       [],
        "TypeB_Recall_kNN":          [],
        "TypeB_F1_kNN":              [],
        "TypeC_Accuracy_kNN":        [],
        "TypeC_Precision_kNN":       [],
        "TypeC_Recall_kNN":          [],
        "TypeC_F1_kNN":              [],
        "TypeC_kept_names_kNN":      [],
        "TypeC_pruned_names_kNN":    [],
        "TypeA_Accuracy_MLP":        [],
        "TypeA_Precision_MLP":       [],
        "TypeA_Recall_MLP":          [],
        "TypeA_F1_MLP":              [],
        "TypeB_Accuracy_MLP":        [],
        "TypeB_Precision_MLP":       [],
        "TypeB_Recall_MLP":          [],
        "TypeB_F1_MLP":              [],
        "TypeC_Accuracy_MLP":        [],
        "TypeC_Precision_MLP":       [],
        "TypeC_Recall_MLP":          [],
        "TypeC_F1_MLP":              [],
        "TypeC_kept_names_MLP":      [],
        "TypeC_pruned_names_MLP":    [],
    }

    # ---- feature selection + SVMs + graphs --------------------------
    top_idx, scaler, variances = select_top_features(tr1["features"], top_k)
    tr1_feat = scaler.transform(tr1["features"][:, top_idx])   # SVM training
    tr2_feat = scaler.transform(tr2["features"][:, top_idx])   # graph training
    
    
    
    te_feat  = scaler.transform(te["features"][:,  top_idx])
    print("train features shape", tr1_feat.shape, tr2_feat.shape, "train features variance", np.var(tr1_feat), np.var(tr2_feat), "seed", seed)
    print("test features shape",  te_feat.shape, "seed", seed, "top_idx", top_idx)

    tr1_labels_bin = tr1['true_labels'].astype(int)
    tr2_labels_bin = tr2['true_labels'].astype(int)
    te_labels_bin  = te['true_labels'].astype(int)

    clfs, pairs = train_pairwise_classifiers(
        tr1_feat, tr1_labels_bin, seed=seed, classifier_type=classifier_type
    )

    t0 = time()
    tr2_graphs = build_all_graphs(tr2_feat, clfs, pairs, weight_mode=weight_mode)
    te_graphs  = build_all_graphs(te_feat,  clfs, pairs, weight_mode=weight_mode)
    print(f"\n--- Built synolitic graphs (mode={weight_mode}) k={tr2_feat.shape[1]} "
          f"in {time()-t0:.1f}s ---")

    _, tr2_desc = process_graphs(tr2_graphs, tr2_feat, "train",
                                 weight_mode=weight_mode,
                                 expensive_descriptors=expensive_descriptors)
    _, te_desc  = process_graphs(te_graphs,  te_feat,  "test",
                                 weight_mode=weight_mode,
                                 expensive_descriptors=expensive_descriptors)

    # ---- Type A projector -------------------------------------------
    proj_a = ProjectorMultiDescriptor(descriptor_a_list)
    proj_a.fit(tr2_desc)
    tr2_scores_a = proj_a.project_batch(tr2_desc)
    te_scores_a  = proj_a.project_batch(te_desc)

    # Type A - kNN
    res_a = kNN_validation(tr2_scores_a, tr2_labels_bin, te_scores_a, te_labels_bin)
    for k, v in res_a.items():
        proj[f"TypeA_{k}"] = v

    # Type A - MLP
    res_a_mlp = MLP_validation(tr2_scores_a, tr2_labels_bin,
                                   te_scores_a, te_labels_bin, seed=seed)
    for k, v in res_a_mlp.items():
        proj[f"TypeA_{k}"] = v

    # ---- Type B projector -------------------------------------------
    # Accept either a bare string ("skew") or a 1-element list (["skew"])
    # from the notebook; Type B is intrinsically 1-D.
    db = descriptor_b[0] if isinstance(descriptor_b, (list, tuple)) else descriptor_b
    proj_b = ProjectorTypeB(db)
    proj_b.fit(None, None)
    tr2_scores_b = proj_b.project_batch(tr2_desc)
    te_scores_b  = proj_b.project_batch(te_desc)
    print("Type B test scores shape:", te_scores_b.shape)

    # Type B - kNN (re-enable if you want kNN for Type B too)
    res_b = kNN_validation(tr2_scores_b, tr2_labels_bin, te_scores_b, te_labels_bin)
    for k, v in res_b.items():
         proj[f"TypeB_{k}"] = v

    # Type B - MLP
    res_b_mlp = MLP_validation(tr2_scores_b, tr2_labels_bin,
                               te_scores_b, te_labels_bin, seed=seed)
    
    for k, v in res_b_mlp.items():
        proj[f"TypeB_{k}"] = v

    # ---- Type C projector -------------------------------------------
    if descriptor_c_list:
        # If a fixed kept-names list was passed (e.g. from fold 0), use it
        # verbatim and skip auto-prune.  Otherwise honour auto_prune_typeC.
        proj_c = ProjectorMultiDescriptor(
            descriptor_c_list,
            auto_prune=auto_prune_typeC,
            prune_threshold=prune_threshold,
            fixed_kept_names=fixed_kept_names_typeC,
        )
        proj_c.fit(tr2_desc)
        if fixed_kept_names_typeC is not None:
            print(f"  Type C fixed kept_names  : {proj_c.kept_names}")
        elif auto_prune_typeC and proj_c.pruned_names:
            print(f"  Type C auto-prune kept   : {proj_c.kept_names}")
            print(f"  Type C auto-prune pruned : {proj_c.pruned_names}")

        proj["TypeC_kept_names"]   = list(proj_c.kept_names)
        proj["TypeC_pruned_names"] = list(proj_c.pruned_names)


        tr2_scores_c = proj_c.project_batch(tr2_desc)
        te_scores_c  = proj_c.project_batch(te_desc)

        # Type C - kNN
        res_c = kNN_validation(tr2_scores_c, tr2_labels_bin, te_scores_c, te_labels_bin)
        for k, v in res_c.items():
            proj[f"TypeC_{k}"] = v

         
        
        # Type C - MLP
        res_c_mlp = MLP_validation(tr2_scores_c, tr2_labels_bin,
                                   te_scores_c, te_labels_bin, seed=seed)
        for k, v in res_c_mlp.items():
            proj[f"TypeC_{k}"] = v
        

    proj["features_variances"] = variances
    proj["top_k"]=top_k
    return proj

def process_Fisher_max_features_Mcpu(top_k: int,
                                      seed: int,
                                      output_dir: str = None):
    """Worker for the Fisher-baseline corrector."""
    tr, te = _load_pickled_features(seed, output_dir)
    print("train features shape", tr["features"].shape, "seed", seed)
    print("test features shape",  te["features"].shape, "seed", seed)

    proj = _empty_proj_record(top_k)

    top_idx, scaler, variances = select_top_features(tr["features"], top_k)
    tr_feat = scaler.transform(tr["features"][:, top_idx])
    te_feat = scaler.transform(te["features"][:, top_idx])

    tr_err_mask = tr["is_error"]
    tr_ok_mask  = ~tr_err_mask
    if tr_err_mask.sum() < 3:
        print("Too few errors in training set.")
        return proj

    base = ProjectorBaseline()
    base.fit(tr_feat[tr_ok_mask], tr_feat[tr_err_mask])
    tr_scores = base.project_batch(tr_feat)
    te_scores = base.project_batch(te_feat)

    proj["Lambda_max"] = base.Lambdas[0]
    proj["Lambda_min"] = base.Lambdas[1]

    res = analyse_F1_by_Deltas_v2(
        (tr_scores[tr_ok_mask], tr_scores[tr_err_mask],
         te_scores, te["is_error"])
    )
    for k, v in res.items():
        proj[k] = v
    return proj


# =====================================================================
# 12. Result aggregation
# =====================================================================
def combined_results(res_list):
    """
    Merge a list of per-top_k worker dicts into a dict-of-lists keyed by
    metric name.  Sorted by top_k ascending.
    """
    res_list = sorted(res_list, key=lambda d: d["top_k"])
    merged = {}
    for d in res_list:
        for k, v in d.items():
            merged.setdefault(k, []).append(v)
    return merged


def split_types_from_combined(combined: dict):
    """
    Given a combined dict that holds Type A,  Type B and Type C keys - 
    the format produced by combined_results
    on the new SGNN worker output - return three dicts:
        typeA_combined  
        typeB_combined   
        typeC_combined  

    'features_variances'  and 'top_k' is replicated into all.
    """
    for required in ("features_variances", "top_k"):
        if required not in combined:
            raise KeyError(f"combined dict is missing {required!r}")

    # Replicate the two shared keys into each per-type dict. (The
    # previous version assigned twice with `=`, which silently dropped
    # `features_variances` from the output.)
    shared = {
        "features_variances": list(combined["features_variances"]),
        "top_k":               list(combined["top_k"]),
    }
    typeA = dict(shared)
    typeB = dict(shared)
    typeC = dict(shared)

    for k, v in combined.items():
        if k in ("features_variances", "top_k"):
            continue
        if k.startswith("TypeA_"):
            typeA[k] = list(v)
        elif k.startswith("TypeB_"):
            typeB[k] = list(v)
        else:
            typeC[k] = list(v)
    return typeA, typeB, typeC

