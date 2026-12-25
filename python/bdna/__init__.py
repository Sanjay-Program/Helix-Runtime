"""
BDNA AI Runtime Python Bindings (PyTorch/XGBoost style)
"""
import os
import sys
import ctypes
from ctypes import cdll, c_void_p, c_int, c_float, c_char_p, c_size_t, c_int64, POINTER, Structure, c_bool

# Load shared library
_lib_path = os.environ.get(
    "BDNA_LIBRARY_PATH",
    os.path.join(os.path.dirname(__file__), "..", "..", "build", "libbdna.so"),
)
if not os.path.exists(_lib_path):
    _lib_path = "libbdna.so"

try:
    _bdna = cdll.LoadLibrary(_lib_path)
except OSError:
    print(f"Warning: Could not load BDNA shared library from {_lib_path}")
    _bdna = None

# ---------------------------------------------------------------------
# C-Types and Structs
# ---------------------------------------------------------------------
BDNA_MAX_DIMS = 8
BDNA_F32 = 0
BDNA_F16 = 1
BDNA_I32 = 2
BDNA_I8  = 3

BDNA_OPT_FUSION = 1 << 0
BDNA_OPT_DEAD_CODE = 1 << 1
BDNA_OPT_CONSTANT_FOLD = 1 << 2
BDNA_OPT_MEMORY_PLAN = 1 << 3
BDNA_OPT_ALL = 0xFFFFFFFF

class bdna_tensor_struct(Structure):
    _fields_ = [
        ("data", c_void_p),
        ("shape", c_int64 * BDNA_MAX_DIMS),
        ("stride", c_int64 * BDNA_MAX_DIMS),
        ("ndim", c_int),
        ("dtype", c_int),
        ("nbytes", c_size_t),
        ("layout", c_int),
        ("nnz", c_int64),
        ("row_ptrs", POINTER(c_int)),
        ("col_indices", POINTER(c_int)),
        ("name", c_char_p * 64)
    ]

# ---------------------------------------------------------------------
# Setup C-API Prototypes
# ---------------------------------------------------------------------
if _bdna:
    # Memory
    _bdna.bdna_allocator_create.argtypes = [c_size_t, c_int]
    _bdna.bdna_allocator_create.restype = c_void_p
    _bdna.bdna_allocator_destroy.argtypes = [c_void_p]

    # Threads
    _bdna.bdna_threadpool_init.argtypes = [c_int]
    _bdna.bdna_threadpool_shutdown.argtypes = []

    # Tensor
    _bdna.bdna_tensor_create.argtypes = [POINTER(c_int64), c_int, c_int]
    _bdna.bdna_tensor_create.restype = POINTER(bdna_tensor_struct)
    _bdna.bdna_tensor_create_sparse_csr.argtypes = [POINTER(c_int64), c_int64, c_int]
    _bdna.bdna_tensor_create_sparse_csr.restype = POINTER(bdna_tensor_struct)
    _bdna.bdna_tensor_free.argtypes = [POINTER(bdna_tensor_struct)]
    _bdna.bdna_tensor_zeros.argtypes = [POINTER(bdna_tensor_struct)]

    # IO
    _bdna.bdna_model_save.argtypes = [c_void_p, c_char_p]
    _bdna.bdna_model_save.restype = c_int
    _bdna.bdna_model_load.argtypes = [c_char_p, c_void_p]
    _bdna.bdna_model_load.restype = c_void_p
    _bdna.bdna_model_from_onnx.argtypes = [c_char_p, c_void_p]
    _bdna.bdna_model_from_onnx.restype = c_void_p

    # Graph
    _bdna.bdna_graph_create.argtypes = [c_void_p]
    _bdna.bdna_graph_create.restype = c_void_p
    _bdna.bdna_graph_destroy.argtypes = [c_void_p]
    _bdna.bdna_graph_compute.argtypes = [c_void_p]
    _bdna.bdna_graph_backward.argtypes = [c_void_p, c_void_p]
    _bdna.bdna_graph_backward.restype = c_int

    # Data Pipeline
    _bdna_dataset_len_cb = ctypes.CFUNCTYPE(c_int, c_void_p)
    _bdna_dataset_get_cb = ctypes.CFUNCTYPE(c_void_p, c_void_p, c_int)
    
    class _bdna_dataset_t(ctypes.Structure):
        _fields_ = [
            ("user_data", c_void_p),
            ("len_fn", _bdna_dataset_len_cb),
            ("get_fn", _bdna_dataset_get_cb)
        ]

    _bdna.bdna_dataloader_create.argtypes = [POINTER(_bdna_dataset_t), c_int, ctypes.c_bool]
    _bdna.bdna_dataloader_create.restype = c_void_p
    _bdna.bdna_dataloader_destroy.argtypes = [c_void_p]
    _bdna.bdna_dataloader_next.argtypes = [c_void_p]
    _bdna.bdna_dataloader_next.restype = c_void_p
    _bdna.bdna_dataloader_reset.argtypes = [c_void_p]

    # Nodes
    _bdna.bdna_graph_value.argtypes = [c_void_p, POINTER(c_int64), c_int, c_int, c_char_p]
    _bdna.bdna_graph_value.restype = c_void_p
    
    _bdna.bdna_graph_set_tensor.argtypes = [c_void_p, POINTER(bdna_tensor_struct)]
    _bdna.bdna_graph_get_tensor.argtypes = [c_void_p, c_void_p]
    _bdna.bdna_graph_get_tensor.restype = POINTER(bdna_tensor_struct)
    _bdna.bdna_graph_get_grad.argtypes = [c_void_p, c_void_p]
    _bdna.bdna_graph_get_grad.restype = POINTER(bdna_tensor_struct)
    
    _bdna.bdna_graph_add.argtypes = [c_void_p, c_void_p, c_void_p]
    _bdna.bdna_graph_add.restype = c_void_p
    _bdna.bdna_graph_linear.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
    _bdna.bdna_graph_linear.restype = c_void_p
    _bdna.bdna_graph_relu.argtypes = [c_void_p, c_void_p]
    _bdna.bdna_graph_relu.restype = c_void_p
    
    # Graph-ML
    _bdna.bdna_graph_scatter.argtypes = [c_void_p, c_void_p, c_void_p]
    _bdna.bdna_graph_scatter.restype = c_void_p
    _bdna.bdna_graph_gather.argtypes = [c_void_p, c_void_p, c_void_p]
    _bdna.bdna_graph_gather.restype = c_void_p

    # Advanced LLM (Phase 17)
    if hasattr(_bdna, 'bdna_graph_flash_attention'):
        _bdna.bdna_graph_flash_attention.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_float, c_bool]
        _bdna.bdna_graph_flash_attention.restype = c_void_p
    
    # GQA (Phase 27)
    _bdna.bdna_graph_grouped_query_attention.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, ctypes.c_float]
    _bdna.bdna_graph_grouped_query_attention.restype = c_void_p
    
    _bdna.bdna_graph_moe_route.argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_int]
    _bdna.bdna_graph_moe_route.restype = c_void_p
    _bdna.bdna_graph_selective_scan.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p]
    _bdna.bdna_graph_selective_scan.restype = c_void_p
    _bdna.bdna_graph_lora_linear.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_float]
    _bdna.bdna_graph_lora_linear.restype = c_void_p
    
    # Online LoRA Updater (Phase 28)
    _bdna.bdna_lora_online_update_f32.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int, ctypes.c_float]

    # Grand Ecosystem Expansion (Phase 20)
    if hasattr(_bdna, 'bdna_graph_ppo_step'):
        # RL
        _bdna.bdna_graph_ppo_step.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        _bdna.bdna_graph_ppo_step.restype = c_void_p
        _bdna.bdna_graph_q_learning.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        _bdna.bdna_graph_q_learning.restype = c_void_p
        
        # Speech
        _bdna.bdna_graph_spectrogram.argtypes = [c_void_p, c_void_p, c_int, c_int]
        _bdna.bdna_graph_spectrogram.restype = c_void_p
        _bdna.bdna_graph_ctc_loss.argtypes = [c_void_p, c_void_p, c_void_p]
        _bdna.bdna_graph_ctc_loss.restype = c_void_p
        
        # GNNs
        _bdna.bdna_graph_gcn_layer.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        _bdna.bdna_graph_gcn_layer.restype = c_void_p
        _bdna.bdna_graph_gat_layer.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int]
        _bdna.bdna_graph_gat_layer.restype = c_void_p
        
        # Advanced CV / Diffusion
        _bdna.bdna_graph_conv3d.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int]
        _bdna.bdna_graph_conv3d.restype = c_void_p
        _bdna.bdna_graph_diffusion_step.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        _bdna.bdna_graph_diffusion_step.restype = c_void_p
        
        # Core Math
        _bdna.bdna_math_svd.argtypes = [c_void_p, c_void_p]
        _bdna.bdna_math_svd.restype = c_void_p
        _bdna.bdna_math_cholesky.argtypes = [c_void_p, c_void_p]
        _bdna.bdna_math_cholesky.restype = c_void_p
        _bdna.bdna_math_qr.argtypes = [c_void_p, c_void_p]
        _bdna.bdna_math_qr.restype = c_void_p

    # Optimizers
    _bdna.bdna_optim_create_sgd.argtypes = [c_void_p, POINTER(c_void_p), c_int, c_float, c_float]
    _bdna.bdna_optim_create_sgd.restype = c_void_p
    
    _bdna.bdna_optim_create_adam.argtypes = [c_void_p, POINTER(c_void_p), c_int, c_float, c_float, c_float, c_float]
    _bdna.bdna_optim_create_adam.restype = c_void_p
    
    _bdna.bdna_optim_step.argtypes = [c_void_p, c_void_p]
    _bdna.bdna_optim_zero_grad.argtypes = [c_void_p, c_void_p]
    _bdna.bdna_optim_destroy.argtypes = [c_void_p]

    # Block Sparse (Phase 26)
    _bdna.bdna_tensor_to_block_sparse.argtypes = [c_void_p, c_int, ctypes.c_float]
    _bdna.bdna_tensor_to_block_sparse.restype = c_void_p
    _bdna.bdna_graph_set_tensor.argtypes = [c_void_p, c_void_p]

    # Ternary / BitNet (Phase 29)
    _bdna.bdna_tensor_to_ternary.argtypes = [c_void_p]
    _bdna.bdna_tensor_to_ternary.restype = c_void_p

    # Graph Optimization (Phase 22)
    _bdna.bdna_graph_optimize.argtypes = [c_void_p, ctypes.c_uint32]
    _bdna.bdna_graph_optimize.restype = c_int

    # AMP Scaler
    _bdna.bdna_amp_scaler_create.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float, c_int]
    _bdna.bdna_amp_scaler_create.restype = c_void_p
    _bdna.bdna_amp_scaler_destroy.argtypes = [c_void_p]
    _bdna.bdna_amp_scaler_scale.argtypes = [c_void_p, c_void_p]
    _bdna.bdna_amp_scaler_step.argtypes = [c_void_p, c_void_p, c_void_p]
    _bdna.bdna_amp_scaler_step.restype = ctypes.c_bool
    _bdna.bdna_amp_scaler_update.argtypes = [c_void_p]

    # Distributed Training (DDP)
    _bdna.bdna_dist_init.argtypes = [c_int]
    _bdna.bdna_dist_init.restype = c_void_p
    _bdna.bdna_dist_allreduce_graph.argtypes = [c_void_p, c_void_p, c_int]
    _bdna.bdna_dist_destroy.argtypes = [c_void_p]
    
    # TCP Ring All-Reduce (Phase 30)
    _bdna.bdna_dist_init_tcp.argtypes = [c_int, c_int, c_char_p, c_int]
    _bdna.bdna_dist_init_tcp.restype = c_void_p
    _bdna.bdna_dist_destroy_tcp.argtypes = [c_void_p]
    _bdna.bdna_dist_allreduce_tcp.argtypes = [c_void_p, c_void_p, ctypes.c_size_t]

    # GPU Backend (Phase 10)
    _bdna.bdna_set_backend.argtypes = [c_int]
    _bdna.bdna_set_backend.restype = c_int

    # Computer Vision (Phase 15)
    class BBoxStruct(ctypes.Structure):
        _fields_ = [
            ("x", ctypes.c_float),
            ("y", ctypes.c_float),
            ("w", ctypes.c_float),
            ("h", ctypes.c_float),
            ("conf", ctypes.c_float),
            ("class_id", ctypes.c_int),
            ("track_id", ctypes.c_int)
        ]
    _bdna.bdna_cv_iou.argtypes = [ctypes.POINTER(BBoxStruct), ctypes.POINTER(BBoxStruct)]
    _bdna.bdna_cv_iou.restype = ctypes.c_float
    _bdna.bdna_cv_nms.argtypes = [ctypes.POINTER(BBoxStruct), c_int, ctypes.c_float, ctypes.c_float]
    _bdna.bdna_cv_nms.restype = c_int

    _bdna.bdna_cv_integral_image_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _bdna.bdna_cv_integral_image_f32.restype = None

    _bdna.bdna_cv_otsu_threshold_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _bdna.bdna_cv_otsu_threshold_f32.restype = ctypes.c_float
    
    _bdna.bdna_cv_guided_filter_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, c_int, ctypes.c_float]
    _bdna.bdna_cv_guided_filter_f32.restype = None
    
    _bdna.bdna_cv_fft2d_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, c_int]
    _bdna.bdna_cv_fft2d_f32.restype = None

    _bdna.bdna_cv_canny_edge_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    _bdna.bdna_cv_canny_edge_f32.restype = None

    _bdna.bdna_cv_winograd_conv3x3_f32.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p]
    _bdna.bdna_cv_winograd_conv3x3_f32.restype = None
    _bdna.bdna_tracker_create.argtypes = [c_int, ctypes.c_float]
    _bdna.bdna_tracker_create.restype = c_void_p
    _bdna.bdna_tracker_destroy.argtypes = [c_void_p]
    _bdna.bdna_tracker_update.argtypes = [c_void_p, ctypes.POINTER(BBoxStruct), c_int]

    # Classic ML
    _bdna.bdna_kmeans_create.argtypes = [c_int, c_int, c_float, c_int]
    _bdna.bdna_kmeans_create.restype = c_void_p
    _bdna.bdna_kmeans_fit.argtypes = [c_void_p, POINTER(bdna_tensor_struct)]
    _bdna.bdna_kmeans_predict.argtypes = [c_void_p, POINTER(bdna_tensor_struct)]
    _bdna.bdna_kmeans_predict.restype = POINTER(bdna_tensor_struct)
    _bdna.bdna_kmeans_free.argtypes = [c_void_p]

    _bdna.bdna_knn_create.argtypes = [c_int]
    _bdna.bdna_knn_create.restype = c_void_p
    _bdna.bdna_knn_fit.argtypes = [c_void_p, POINTER(bdna_tensor_struct), POINTER(bdna_tensor_struct)]
    _bdna.bdna_knn_predict.argtypes = [c_void_p, POINTER(bdna_tensor_struct)]
    _bdna.bdna_knn_predict.restype = POINTER(bdna_tensor_struct)
    _bdna.bdna_knn_free.argtypes = [c_void_p]

    _bdna.bdna_tree_ensemble_create.argtypes = [c_int, c_int, c_int]
    _bdna.bdna_tree_ensemble_create.restype = c_void_p
    _bdna.bdna_tree_ensemble_destroy.argtypes = [c_void_p]
    _bdna.bdna_gbdt_predict.argtypes = [c_void_p, POINTER(bdna_tensor_struct), POINTER(bdna_tensor_struct)]
    _bdna.bdna_isolation_forest_score.argtypes = [c_void_p, POINTER(c_float)]
    _bdna.bdna_isolation_forest_score.restype = c_float


class Tensor:
    """Python wrapper for bdna_tensor_t, with NumPy zero-copy."""
    def __init__(self, shape=None, dtype=BDNA_F32, _c_ptr=None):
        if _c_ptr:
            self._ptr = _c_ptr
        else:
            if not shape:
                raise ValueError("shape must be provided")
            c_shape = (c_int64 * len(shape))(*shape)
            self._ptr = _bdna.bdna_tensor_create(c_shape, len(shape), dtype)
            
        self.shape = tuple(self._ptr.contents.shape[:self._ptr.contents.ndim])
    
    @staticmethod
    def from_list(data_list, shape, dtype=BDNA_F32):
        """Creates a BDNA Tensor from a nested Python list without numpy."""
        t = Tensor(shape=shape, dtype=dtype)
        
        # Flatten list
        flat = []
        def flatten(lst):
            for i in lst:
                if isinstance(i, list): flatten(i)
                else: flat.append(float(i))
        flatten(data_list)
        
        # Copy to C
        c_array = (c_float * len(flat))(*flat)
        ctypes.memmove(t._ptr.contents.data, c_array, len(flat) * 4)
        return t

    @staticmethod
    def sparse_csr_from_lists(shape, row_ptrs, col_indices, values):
        """Creates a Sparse CSR Tensor from Python lists."""
        c_shape = (c_int64 * len(shape))(*shape)
        nnz = len(values)
        ptr = _bdna.bdna_tensor_create_sparse_csr(c_shape, nnz, BDNA_F32)
        
        # Copy data arrays
        c_values = (c_float * nnz)(*values)
        ctypes.memmove(ptr.contents.data, c_values, nnz * 4)
        
        c_rows = (c_int * len(row_ptrs))(*row_ptrs)
        ctypes.memmove(ptr.contents.row_ptrs, c_rows, len(row_ptrs) * 4)
        
        c_cols = (c_int * nnz)(*col_indices)
        ctypes.memmove(ptr.contents.col_indices, c_cols, nnz * 4)
        
        return Tensor(_c_ptr=ptr)

    def to_list(self):
        """Returns a Python list of the Tensor's data."""
        if self._ptr.contents.dtype != BDNA_F32:
            raise NotImplementedError("Only F32 supported")
        
        nelements = 1
        for s in self.shape: nelements *= s
        
        buf = ctypes.cast(self._ptr.contents.data, POINTER(c_float * nelements))
        return list(buf.contents)

    def zeros_(self):
        _bdna.bdna_tensor_zeros(self._ptr)
        return self

    def __del__(self):
        # We don't free if it's tied to an arena, but bdna_tensor_free handles this safely.
        pass

    def cv_integral_image(self):
        dst = Tensor(shape=self.shape, dtype=self._ptr.contents.dtype)
        _bdna.bdna_cv_integral_image_f32(self._ptr, dst._ptr)
        return dst

    def cv_otsu_threshold(self):
        dst = Tensor(shape=self.shape, dtype=self._ptr.contents.dtype)
        thresh = _bdna.bdna_cv_otsu_threshold_f32(self._ptr, dst._ptr)
        return dst, thresh

    def cv_guided_filter(self, guide, r, eps):
        dst = Tensor(shape=self.shape, dtype=self._ptr.contents.dtype)
        _bdna.bdna_cv_guided_filter_f32(guide._ptr, self._ptr, dst._ptr, r, eps)
        return dst

    def cv_fft2d(self, imag_tensor, inverse=False):
        dst_real = Tensor(shape=self.shape, dtype=self._ptr.contents.dtype)
        dst_imag = Tensor(shape=self.shape, dtype=self._ptr.contents.dtype)
        _bdna.bdna_cv_fft2d_f32(self._ptr, imag_tensor._ptr if imag_tensor else None, dst_real._ptr, dst_imag._ptr, 1 if inverse else 0)
        return dst_real, dst_imag

    def cv_canny_edge(self, low_thresh, high_thresh):
        dst = Tensor(shape=self.shape, dtype=self._ptr.contents.dtype)
        _bdna.bdna_cv_canny_edge_f32(self._ptr, dst._ptr, low_thresh, high_thresh)
        return dst

    def cv_winograd_conv3x3(self, kernel_list):
        dst = Tensor(shape=self.shape, dtype=self._ptr.contents.dtype)
        ArrType = ctypes.c_float * 9
        kernel_arr = ArrType(*kernel_list)
        _bdna.bdna_cv_winograd_conv3x3_f32(self._ptr, kernel_arr, dst._ptr)
        return dst

class Value:
    """A Node/Value in the computational Graph IR."""
    def __init__(self, graph, _c_ptr):
        self.graph = graph
        self._ptr = _c_ptr

    def __add__(self, other):
        return Value(self.graph, _bdna.bdna_graph_add(self.graph._ptr, self._ptr, other._ptr))

    def relu(self):
        return Value(self.graph, _bdna.bdna_graph_relu(self.graph._ptr, self._ptr))
        
    def to_block_sparse(self, block_size=16, sparsity_threshold=0.5):
        t = self.tensor()
        if not t:
            raise RuntimeError("Graph must be computed/planned before making tensors sparse.")
        sparse_tensor_ptr = _bdna.bdna_tensor_to_block_sparse(t._ptr, block_size, sparsity_threshold)
        if sparse_tensor_ptr:
            _bdna.bdna_graph_set_tensor(self._ptr, sparse_tensor_ptr)
            return True
        return False
        
    def to_ternary(self):
        t = self.tensor()
        if not t:
            raise RuntimeError("Graph must be computed/planned before making tensors ternary.")
        ternary_tensor_ptr = _bdna.bdna_tensor_to_ternary(t._ptr)
        if ternary_tensor_ptr:
            _bdna.bdna_graph_set_tensor(self._ptr, ternary_tensor_ptr)
            return True
        return False

    def set_tensor(self, tensor):
        _bdna.bdna_graph_set_tensor(self._ptr, tensor._ptr)
        
    def tensor(self):
        """Returns the computed output Tensor for this value."""
        ptr = _bdna.bdna_graph_get_tensor(self.graph._ptr, self._ptr)
        if not ptr:
            return None
        return Tensor(_c_ptr=ptr)

    def grad(self):
        """Returns the computed gradient Tensor for this value."""
        grad_ptr = _bdna.bdna_graph_get_grad(self.graph._ptr, self._ptr)
        if not grad_ptr:
            return None
        return Tensor(_c_ptr=grad_ptr)

class Graph:
    """Zero-allocation compute graph for training and inference."""
    def __init__(self, allocator=None):
        alloc_ptr = allocator._ptr if allocator else None
        self._ptr = _bdna.bdna_graph_create(alloc_ptr)

    def value(self, shape, name=""):
        c_shape = (c_int64 * len(shape))(*shape)
        c_name = ctypes.c_char_p(name.encode('utf-8'))
        v_ptr = _bdna.bdna_graph_value(self._ptr, c_shape, len(shape), BDNA_F32, c_name)
        return Value(self, v_ptr)

    def optimize(self, flags):
        """Runs the AI Compiler optimization passes."""
        return _bdna.bdna_graph_optimize(self._ptr, flags)

    # Phase 20 Ecosystem Expansion
    def ppo_step(self, state, action, reward):
        c = _bdna.bdna_graph_ppo_step(self._ptr, state._ptr, action._ptr, reward._ptr)
        return Value(self, c)

    def q_learning(self, state, action, next_state):
        c = _bdna.bdna_graph_q_learning(self._ptr, state._ptr, action._ptr, next_state._ptr)
        return Value(self, c)

    def spectrogram(self, audio_waveform, n_fft=400, hop_length=160):
        c = _bdna.bdna_graph_spectrogram(self._ptr, audio_waveform._ptr, n_fft, hop_length)
        return Value(self, c)

    def ctc_loss(self, logits, targets):
        c = _bdna.bdna_graph_ctc_loss(self._ptr, logits._ptr, targets._ptr)
        return Value(self, c)

    def gcn_layer(self, x, edge_index, weight):
        c = _bdna.bdna_graph_gcn_layer(self._ptr, x._ptr, edge_index._ptr, weight._ptr)
        return Value(self, c)

    def gat_layer(self, x, edge_index, weight, heads=1):
        c = _bdna.bdna_graph_gat_layer(self._ptr, x._ptr, edge_index._ptr, weight._ptr, heads)
        return Value(self, c)

    def conv3d(self, x, w, bias=None, stride=1, padding=0):
        c = _bdna.bdna_graph_conv3d(self._ptr, x._ptr, w._ptr, bias._ptr if bias else None, stride, padding)
        return Value(self, c)

    def diffusion_step(self, x, time_embedding, noise_pred):
        c = _bdna.bdna_graph_diffusion_step(self._ptr, x._ptr, time_embedding._ptr, noise_pred._ptr)
        return Value(self, c)

    def svd(self, x):
        c = _bdna.bdna_math_svd(self._ptr, x._ptr)
        return Value(self, c)

    def cholesky(self, x):
        c = _bdna.bdna_math_cholesky(self._ptr, x._ptr)
        return Value(self, c)

    def qr(self, x):
        c = _bdna.bdna_math_qr(self._ptr, x._ptr)
        return Value(self, c)

    def conv2d(self, x, weight, bias=None, stride=1, padding=0):
        c = _bdna.bdna_graph_conv2d(self._ptr, x._ptr, weight._ptr, bias._ptr if bias else None, stride, stride, padding, padding, 1, 1)
        return Value(self, c)

    def patch_embed(self, x, weight, bias=None, patch_size=16, stride=16):
        c = _bdna.bdna_graph_patch_embed(self._ptr, x._ptr, weight._ptr, bias._ptr if bias else None, patch_size, stride)
        return Value(self, c)
        
    def flash_attention(self, q, k, v, mask=None, scale=1.0, causal=False):
        m_ptr = mask._ptr if mask else None
        return Value(self, _bdna.bdna_graph_flash_attention(self._ptr, q._ptr, k._ptr, v._ptr, m_ptr, scale, causal))
        
    def gqa(self, q, k, v, num_q_heads, num_kv_heads, scale=1.0):
        return Value(self, _bdna.bdna_graph_grouped_query_attention(self._ptr, q._ptr, k._ptr, v._ptr, num_q_heads, num_kv_heads, scale))

    def moe_route(self, x, gating_weights, top_k=2, num_experts=8):
        c = _bdna.bdna_graph_moe_route(self._ptr, x._ptr, gating_weights._ptr, top_k, num_experts)
        return Value(self, c)

    def selective_scan(self, u, delta, A=None, B=None, C=None, D=None):
        c = _bdna.bdna_graph_selective_scan(self._ptr, u._ptr, delta._ptr, 
                                            A._ptr if A else None, B._ptr if B else None, 
                                            C._ptr if C else None, D._ptr if D else None)
        return Value(self, c)

    def lora_linear(self, x, w_frozen, lora_a, lora_b, scaling=1.0):
        c = _bdna.bdna_graph_lora_linear(self._ptr, x._ptr, w_frozen._ptr, lora_a._ptr, lora_b._ptr, scaling)
        return Value(self, c)

    def svm_predict(self, x, w, b):
        return Value(self, _bdna.bdna_graph_svm_predict(self._ptr, x._ptr, w._ptr, b._ptr))

    def linear(self, x, w, b):
        return Value(self, _bdna.bdna_graph_linear(self._ptr, x._ptr, w._ptr, b._ptr))

    def scatter(self, node_features, sparse_graph):
        """Graph-ML: Scatter messages over a sparse topology."""
        return Value(self, _bdna.bdna_graph_scatter(self._ptr, node_features._ptr, sparse_graph._ptr))

    def gather(self, node_features, sparse_graph):
        """Graph-ML: Gather messages from neighbors over a sparse topology."""
        return Value(self, _bdna.bdna_graph_gather(self._ptr, node_features._ptr, sparse_graph._ptr))

    def compute(self):
        """Forward pass"""
        _bdna.bdna_graph_compute(self._ptr)

    def backward(self, loss_value):
        """Autograd Backward Pass"""
        _bdna.bdna_graph_backward(self._ptr, loss_value._ptr)

    def save(self, path):
        """Saves the graph topology and parameters to a binary .bdna file."""
        return _bdna.bdna_model_save(self._ptr, path.encode('utf-8'))

    @staticmethod
    def load(path, allocator):
        """Loads a graph topology and parameters from a binary .bdna file."""
        ptr = _bdna.bdna_model_load(path.encode('utf-8'), allocator._ptr)
        if not ptr:
            raise RuntimeError(f"Failed to load model from {path}")
        g = Graph(allocator)
        # Destroy the auto-created ptr and replace it
        _bdna.bdna_graph_destroy(g._ptr)
        g._ptr = ptr
        return g

    @staticmethod
    def from_onnx(path, allocator):
        """Loads a graph topology directly from an ONNX protobuf file."""
        ptr = _bdna.bdna_model_from_onnx(path.encode('utf-8'), allocator._ptr)
        if not ptr:
            raise RuntimeError(f"Failed to parse ONNX model from {path}")
        g = Graph(allocator)
        _bdna.bdna_graph_destroy(g._ptr)
        g._ptr = ptr
        return g

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_graph_destroy(self._ptr)


class Optimizer:
    def __init__(self, allocator, params):
        self._ptr = None
        self.allocator = allocator
        self.params = params
        
    def step(self, graph):
        if self._ptr:
            _bdna.bdna_optim_step(self._ptr, graph._ptr)
            
    def zero_grad(self, graph):
        if self._ptr:
            _bdna.bdna_optim_zero_grad(self._ptr, graph._ptr)
            
    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_optim_destroy(self._ptr)

class SGD(Optimizer):
    def __init__(self, allocator, params, lr=0.01, momentum=0.9):
        super().__init__(allocator, params)
        c_params = (c_void_p * len(params))(*[ctypes.cast(p._ptr, ctypes.c_void_p) for p in params])
        self._ptr = _bdna.bdna_optim_create_sgd(allocator._ptr, c_params, len(params), lr, momentum)

class Adam(Optimizer):
    def __init__(self, allocator, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(allocator, params)
        c_params = (c_void_p * len(params))(*[ctypes.cast(p._ptr, ctypes.c_void_p) for p in params])
        self._ptr = _bdna.bdna_optim_create_adam(allocator._ptr, c_params, len(params), lr, beta1, beta2, eps)


class AMPScaler:
    """PyTorch-compatible Automatic Mixed Precision GradScaler."""
    def __init__(self, init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000):
        self._ptr = _bdna.bdna_amp_scaler_create(init_scale, growth_factor, backoff_factor, growth_interval)
        
    def scale(self, loss):
        """Scales the loss inplace."""
        _bdna.bdna_amp_scaler_scale(self._ptr, loss._ptr)
        return loss

    def step(self, optimizer, graph) -> bool:
        """Unscales gradients and steps the optimizer. Returns True if successful, False if overflowed."""
        return _bdna.bdna_amp_scaler_step(self._ptr, optimizer._ptr, graph._ptr)

    def update(self):
        """Updates the scale factor after a successful step."""
        _bdna.bdna_amp_scaler_update(self._ptr)

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_amp_scaler_destroy(self._ptr)


# Global Process Group
_default_pg = None

def init_process_group(world_size: int):
    global _default_pg
    _default_pg = _bdna.bdna_dist_init(world_size)

class DistributedDataParallel:
    def __init__(self, graph, rank):
        if _default_pg is None:
            raise RuntimeError("Default process group has not been initialized, please call init_process_group.")
        self.graph = graph
        self.rank = rank

    def sync_gradients(self):
        """Averages the gradients across all parallel ranks. Blocking operation."""
        _bdna.bdna_dist_allreduce_graph(_default_pg, self.graph._ptr, self.rank)

        _bdna.bdna_dist_allreduce_graph(_default_pg, self.graph._ptr, self.rank)

class BoundingBox:
    def __init__(self, x, y, w, h, conf=1.0, class_id=0, track_id=-1):
        self._struct = BBoxStruct()
        self._struct.x = x
        self._struct.y = y
        self._struct.w = w
        self._struct.h = h
        self._struct.conf = conf
        self._struct.class_id = class_id
        self._struct.track_id = track_id

    @staticmethod
    def nms(boxes, iou_threshold=0.45, conf_threshold=0.25):
        if not boxes:
            return []
        arr = (BBoxStruct * len(boxes))()
        for i, b in enumerate(boxes):
            arr[i] = b._struct
        
        kept_count = _bdna.bdna_cv_nms(arr, len(boxes), iou_threshold, conf_threshold)
        
        res = []
        for i in range(kept_count):
            new_b = BoundingBox(arr[i].x, arr[i].y, arr[i].w, arr[i].h, arr[i].conf, arr[i].class_id, arr[i].track_id)
            res.append(new_b)
        return res

class Tracker:
    """ByteTrack-lite multi-object tracker."""
    def __init__(self, max_age=30, iou_threshold=0.3):
        self._ptr = _bdna.bdna_tracker_create(max_age, iou_threshold)
        
    def update(self, boxes):
        if not boxes: return []
        arr = (BBoxStruct * len(boxes))()
        for i, b in enumerate(boxes):
            arr[i] = b._struct
            
        _bdna.bdna_tracker_update(self._ptr, arr, len(boxes))
        
        # Pull back track IDs
        for i, b in enumerate(boxes):
            b._struct.track_id = arr[i].track_id
            
        return boxes
        
    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_tracker_destroy(self._ptr)

class KMeans:
    def __init__(self, k, max_iters=100, tol=1e-4, feature_dim=2):
        self._ptr = _bdna.bdna_kmeans_create(k, max_iters, tol, feature_dim)

    def fit(self, data_tensor):
        _bdna.bdna_kmeans_fit(self._ptr, data_tensor._ptr)

    def predict(self, data_tensor):
        out_ptr = _bdna.bdna_kmeans_predict(self._ptr, data_tensor._ptr)
        return Tensor(_c_ptr=out_ptr) if out_ptr else None

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_kmeans_free(self._ptr)

class KNeighborsClassifier:
    def __init__(self, k):
        self._ptr = _bdna.bdna_knn_create(k)

    def fit(self, X_tensor, y_tensor):
        _bdna.bdna_knn_fit(self._ptr, X_tensor._ptr, y_tensor._ptr)

    def predict(self, X_tensor):
        out_ptr = _bdna.bdna_knn_predict(self._ptr, X_tensor._ptr)
        return Tensor(_c_ptr=out_ptr) if out_ptr else None

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_knn_free(self._ptr)

class GradientBoostingClassifier:
    def __init__(self, num_trees=100, max_depth=3, num_features=2):
        self._ptr = _bdna.bdna_tree_ensemble_create(num_trees, max_depth, num_features)

    def predict(self, X_tensor, out_tensor):
        _bdna.bdna_gbdt_predict(self._ptr, X_tensor._ptr, out_tensor._ptr)

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_tree_ensemble_destroy(self._ptr)

class IsolationForest:
    def __init__(self, num_trees=100, max_depth=8, num_features=2):
        self._ptr = _bdna.bdna_tree_ensemble_create(num_trees, max_depth, num_features)

    def score_sample(self, sample_list):
        # sample_list should be a list of floats
        c_sample = (c_float * len(sample_list))(*sample_list)
        return _bdna.bdna_isolation_forest_score(self._ptr, ctypes.cast(c_sample, POINTER(c_float)))

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_tree_ensemble_destroy(self._ptr)

class Dataset:
    def __init__(self):
        pass

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError

class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # Keep references to the callbacks so they aren't garbage collected
        self._len_cb = _bdna_dataset_len_cb(self._c_len)
        self._get_cb = _bdna_dataset_get_cb(self._c_get)
        
        self._c_dataset = _bdna_dataset_t()
        self._c_dataset.user_data = None
        self._c_dataset.len_fn = self._len_cb
        self._c_dataset.get_fn = self._get_cb
        
        self._ptr = _bdna.bdna_dataloader_create(ctypes.byref(self._c_dataset), batch_size, shuffle)

    def _c_len(self, user_data):
        return len(self.dataset)

    def _c_get(self, user_data, idx):
        tensor = self.dataset[idx]
        if tensor is None:
            return None
        # We must return a newly created tensor ptr because the C engine takes ownership
        clone_ptr = _bdna.bdna_tensor_clone(tensor._ptr) if hasattr(_bdna, 'bdna_tensor_clone') else None
        if not clone_ptr:
            # Manual clone if C function doesn't exist yet
            clone = Tensor.from_list(tensor.to_list(), shape=tensor.shape)
            # Detach the pointer so python's garbage collector doesn't free it when clone goes out of scope
            ptr = clone._ptr
            clone._ptr = None 
            if ptr:
                return ctypes.cast(ptr, ctypes.c_void_p).value
            return 0
        if clone_ptr:
            return ctypes.cast(clone_ptr, ctypes.c_void_p).value
        return 0

    def __iter__(self):
        _bdna.bdna_dataloader_reset(self._ptr)
        return self

    def __next__(self):
        ptr = _bdna.bdna_dataloader_next(self._ptr)
        if not ptr:
            raise StopIteration
        # Cast the int back to the correct ctypes pointer
        tensor_ptr = ctypes.cast(ptr, POINTER(bdna_tensor_struct))
        return Tensor(_c_ptr=tensor_ptr)

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_dataloader_destroy(self._ptr)

class BDNAAllocator:
    HOST_PINNED = 0
    NUMA_LOCAL = 1
    MAPPED = 2

    def __init__(self, capacity_bytes, tier=NUMA_LOCAL):
        self._ptr = _bdna.bdna_allocator_create(capacity_bytes, tier)

    def __del__(self):
        if hasattr(self, '_ptr') and self._ptr:
            _bdna.bdna_allocator_destroy(self._ptr)

def init_runtime(num_threads=0):
    if _bdna: _bdna.bdna_threadpool_init(num_threads)

def shutdown_runtime():
    if _bdna: _bdna.bdna_threadpool_shutdown()

def online_lora_step(x_val, dy_val, lora_a_val, lora_b_val, lr=0.01):
    """Real-time online streaming update of LoRA weights without a backward pass."""
    x_ptr = x_val.tensor()._ptr.contents.data
    dy_ptr = dy_val.tensor()._ptr.contents.data
    a_ptr = lora_a_val.tensor()._ptr.contents.data
    b_ptr = lora_b_val.tensor()._ptr.contents.data
    
    in_f = lora_a_val.tensor()._ptr.contents.shape[1]
    rank = lora_a_val.tensor()._ptr.contents.shape[0]
    out_f = lora_b_val.tensor()._ptr.contents.shape[0]
    
    _bdna.bdna_lora_online_update_f32(x_ptr, dy_ptr, a_ptr, b_ptr, in_f, rank, out_f, lr)

# =============================================================================
# TCP Distributed OS (Phase 30)
# =============================================================================

class TCPDistOS:
    def __init__(self, rank, world_size, master_ip="127.0.0.1", master_port=29500):
        self.rank = rank
        self.world_size = world_size
        ip_bytes = master_ip.encode('utf-8')
        self._ptr = _bdna.bdna_dist_init_tcp(rank, world_size, ip_bytes, master_port)
        if not self._ptr:
            raise RuntimeError("Failed to initialize TCP Distributed OS")
            
    def allreduce(self, tensor_val):
        """Perform in-place Ring All-Reduce on a given BDNA tensor value."""
        t_ptr = tensor_val.tensor()._ptr
        data_ptr = t_ptr.contents.data
        count = 1
        for i in range(t_ptr.contents.ndim):
            count *= t_ptr.contents.shape[i]
            
        _bdna.bdna_dist_allreduce_tcp(self._ptr, data_ptr, count)
        
    def destroy(self):
        if self._ptr:
            _bdna.bdna_dist_destroy_tcp(self._ptr)
            self._ptr = None

    def __del__(self):
        self.destroy()

def set_backend(backend_str):
    """Sets the hardware backend ('cpu', 'cuda', 'metal')."""
    if backend_str.lower() == 'cpu':
        res = _bdna.bdna_set_backend(0)
    elif backend_str.lower() == 'cuda':
        res = _bdna.bdna_set_backend(1)
    elif backend_str.lower() == 'metal':
        res = _bdna.bdna_set_backend(2)
    else:
        raise ValueError(f"Unknown backend {backend_str}")
    
    if res != 0:
        print(f"Warning: Backend '{backend_str}' is not supported by this build. Falling back to CPU.", file=sys.stderr)

# =============================================================================
# Native Tiny Decoder (BDM1)
# =============================================================================

class ModelConfig(Structure):
    _fields_ = [
        ("architecture", ctypes.c_char * 64),
        ("weight_format", ctypes.c_char * 32),
        ("vocabulary_size", c_int),
        ("hidden_size", c_int),
        ("intermediate_size", c_int),
        ("num_hidden_layers", c_int),
        ("num_attention_heads", c_int),
        ("num_key_value_heads", c_int),
        ("head_dim", c_int),
        ("context_length", c_int),
        ("bos_token_id", c_int),
        ("eos_token_id", c_int),
        ("pad_token_id", c_int),
        ("rms_norm_eps", c_float),
        ("rope_theta", c_float),
        ("memory_limit_bytes", ctypes.c_uint64),
        ("tie_word_embeddings", c_int),
    ]

class GenerationConfig(Structure):
    _fields_ = [
        ("temperature", c_float),
        ("top_k", c_int),
        ("top_p", c_float),
        ("max_new_tokens", c_int),
        ("seed", ctypes.c_uint),
    ]

if _bdna:
    _bdna.bdna_model_config_init.argtypes = [POINTER(ModelConfig)]
    _bdna.bdna_model_config_init.restype = c_int
    _bdna.bdna_model_config_tinystories_byte_gpt.argtypes = [POINTER(ModelConfig)]
    _bdna.bdna_model_config_tinystories_byte_gpt.restype = c_int
    _bdna.bdna_model_config_load.argtypes = [c_char_p, POINTER(ModelConfig)]
    _bdna.bdna_model_config_load.restype = c_int
    _bdna.bdna_native_model_load.argtypes = [c_char_p, POINTER(ModelConfig)]
    _bdna.bdna_native_model_load.restype = c_void_p
    _bdna.bdna_native_model_load_safetensors.argtypes = [c_char_p, POINTER(ModelConfig)]
    _bdna.bdna_native_model_load_safetensors.restype = c_void_p
    _bdna.bdna_native_model_load_safetensors_ex.argtypes = [
        c_char_p, POINTER(ModelConfig), POINTER(c_void_p),
        POINTER(ctypes.c_char), c_size_t
    ]
    _bdna.bdna_native_model_load_safetensors_ex.restype = c_int
    _bdna.bdna_model_destroy.argtypes = [c_void_p]
    _bdna.bdna_model_reset.argtypes = [c_void_p]
    _bdna.bdna_model_reset.restype = c_int
    _bdna.bdna_model_prefill.argtypes = [c_void_p, POINTER(c_int), c_size_t]
    _bdna.bdna_model_prefill.restype = c_int
    _bdna.bdna_model_decode.argtypes = [c_void_p, c_int, POINTER(c_int)]
    _bdna.bdna_model_decode.restype = c_int
    _bdna.bdna_model_get_logits.argtypes = [c_void_p, POINTER(c_float), c_size_t]
    _bdna.bdna_model_get_logits.restype = c_int
    _bdna.bdna_model_tokenizer_load.argtypes = [c_char_p]
    _bdna.bdna_model_tokenizer_load.restype = c_void_p
    _bdna.bdna_model_tokenizer_load_huggingface.argtypes = [c_char_p]
    _bdna.bdna_model_tokenizer_load_huggingface.restype = c_void_p
    _bdna.bdna_model_tokenizer_byte_level_create.restype = c_void_p
    _bdna.bdna_model_tokenizer_destroy.argtypes = [c_void_p]
    _bdna.bdna_model_tokenizer_encode.argtypes = [
        c_void_p, c_char_p, POINTER(c_int), c_size_t, POINTER(c_size_t)
    ]
    _bdna.bdna_model_tokenizer_encode.restype = c_int
    _bdna.bdna_model_tokenizer_decode.argtypes = [
        c_void_p, POINTER(c_int), c_size_t, POINTER(c_void_p)
    ]
    _bdna.bdna_model_tokenizer_decode.restype = c_int
    _bdna.bdna_model_tokenizer_decode_bytes.argtypes = [
        c_void_p, POINTER(c_int), c_size_t, POINTER(c_void_p), POINTER(c_size_t)
    ]
    _bdna.bdna_model_tokenizer_decode_bytes.restype = c_int
    _bdna.bdna_model_string_free.argtypes = [c_void_p]
    _bdna.bdna_model_generate.argtypes = [
        c_void_p, c_void_p, POINTER(c_int), c_size_t, POINTER(GenerationConfig),
        POINTER(c_int), c_size_t, POINTER(c_size_t)
    ]
    _bdna.bdna_model_generate.restype = c_int


def _load_safetensors_model(weights_path, config):
    model_ptr = c_void_p()
    error_message = ctypes.create_string_buffer(192)
    status = _bdna.bdna_native_model_load_safetensors_ex(
        os.fsencode(weights_path), ctypes.byref(config), ctypes.byref(model_ptr),
        error_message, len(error_message)
    )
    if status != 0 or not model_ptr.value:
        detail = error_message.value.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Failed to load Safetensors model (status {status}): "
            f"{detail or 'native loader returned no model'}"
        )
    return model_ptr.value


class NativeModel:
    def __init__(self, config_path, weights_path):
        if not _bdna:
            raise RuntimeError("BDNA shared library is unavailable")
        self.config = ModelConfig()
        status = _bdna.bdna_model_config_load(
            os.fsencode(config_path), ctypes.byref(self.config)
        )
        if status != 0:
            raise ValueError("Invalid model configuration")
        if self.config.weight_format.decode("ascii") == "safetensors":
            self._ptr = _load_safetensors_model(weights_path, self.config)
        else:
            self._ptr = _bdna.bdna_native_model_load(
                os.fsencode(weights_path), ctypes.byref(self.config)
            )
        if not self._ptr:
            raise RuntimeError("Failed to load native model weights")

    def _ensure_open(self):
        if not getattr(self, "_ptr", None):
            raise RuntimeError("Native model is closed")

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    @classmethod
    def tinystories(cls, weights_path):
        if not _bdna:
            raise RuntimeError("BDNA shared library is unavailable")
        instance = cls.__new__(cls)
        instance.config = ModelConfig()
        status = _bdna.bdna_model_config_tinystories_byte_gpt(
            ctypes.byref(instance.config)
        )
        if status != 0:
            raise RuntimeError("Failed to initialize TinyStories model config")
        instance._ptr = _load_safetensors_model(weights_path, instance.config)
        return instance

    def reset(self):
        self._ensure_open()
        if _bdna.bdna_model_reset(self._ptr) != 0:
            raise RuntimeError("Failed to reset model")

    def prefill(self, token_ids):
        self._ensure_open()
        data = (c_int * len(token_ids))(*token_ids)
        if _bdna.bdna_model_prefill(self._ptr, data, len(token_ids)) != 0:
            raise RuntimeError("Failed to prefill model")

    def decode(self, token_id):
        self._ensure_open()
        output = c_int()
        if _bdna.bdna_model_decode(self._ptr, token_id, ctypes.byref(output)) != 0:
            raise RuntimeError("Failed to decode model token")
        return output.value

    def generate(self, tokenizer, prompt_ids, generation=None):
        self._ensure_open()
        tokenizer._ensure_open()
        if generation is None:
            generation = GenerationConfig(0.0, 0, 1.0, 64, 1)
        prompt = (c_int * len(prompt_ids))(*prompt_ids)
        generated = (c_int * generation.max_new_tokens)()
        count = c_size_t()
        status = _bdna.bdna_model_generate(
            self._ptr, tokenizer._ptr, prompt, len(prompt_ids),
            ctypes.byref(generation), generated, generation.max_new_tokens,
            ctypes.byref(count)
        )
        if status != 0:
            raise RuntimeError("Failed to generate model tokens")
        return list(generated[:count.value])

    def get_logits(self):
        self._ensure_open()
        logits = (c_float * self.config.vocabulary_size)()
        status = _bdna.bdna_model_get_logits(
            self._ptr, logits, self.config.vocabulary_size
        )
        if status != 0:
            raise RuntimeError("Failed to retrieve model logits")
        return list(logits)

    def close(self):
        if getattr(self, "_ptr", None):
            _bdna.bdna_model_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()

class NativeTokenizer:
    def __init__(self, vocab_path):
        if not _bdna:
            raise RuntimeError("BDNA shared library is unavailable")
        self._ptr = _bdna.bdna_model_tokenizer_load(os.fsencode(vocab_path))
        if not self._ptr:
            raise RuntimeError("Failed to load tokenizer vocabulary")

    def _ensure_open(self):
        if not getattr(self, "_ptr", None):
            raise RuntimeError("Native tokenizer is closed")

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    @classmethod
    def byte_level(cls):
        if not _bdna:
            raise RuntimeError("BDNA shared library is unavailable")
        instance = cls.__new__(cls)
        instance._ptr = _bdna.bdna_model_tokenizer_byte_level_create()
        if not instance._ptr:
            raise RuntimeError("Failed to create byte-level tokenizer")
        return instance

    @classmethod
    def from_huggingface(cls, tokenizer_json):
        if not _bdna:
            raise RuntimeError("BDNA shared library is unavailable")
        instance = cls.__new__(cls)
        instance._ptr = _bdna.bdna_model_tokenizer_load_huggingface(
            os.fsencode(tokenizer_json)
        )
        if not instance._ptr:
            raise RuntimeError(
                "Failed to load supported Hugging Face byte-level BPE tokenizer"
            )
        return instance

    def encode(self, text, capacity=4096):
        self._ensure_open()
        output = (c_int * capacity)()
        count = c_size_t()
        status = _bdna.bdna_model_tokenizer_encode(
            self._ptr, text.encode("utf-8"), output, capacity,
            ctypes.byref(count)
        )
        if status != 0:
            raise RuntimeError("Failed to encode tokenizer text")
        return list(output[:count.value])

    def decode(self, token_ids):
        self._ensure_open()
        data = (c_int * len(token_ids))(*token_ids)
        output = c_void_p()
        status = _bdna.bdna_model_tokenizer_decode(
            self._ptr, data, len(token_ids), ctypes.byref(output)
        )
        if status != 0:
            raise RuntimeError("Failed to decode tokenizer IDs")
        try:
            return ctypes.string_at(output).decode("utf-8")
        finally:
            _bdna.bdna_model_string_free(output)

    def decode_bytes(self, token_ids):
        self._ensure_open()
        data = (c_int * len(token_ids))(*token_ids)
        output = c_void_p()
        output_size = c_size_t()
        status = _bdna.bdna_model_tokenizer_decode_bytes(
            self._ptr, data, len(token_ids),
            ctypes.byref(output), ctypes.byref(output_size)
        )
        if status != 0:
            raise RuntimeError("Failed to decode byte-level token IDs")
        try:
            return ctypes.string_at(output, output_size.value)
        finally:
            _bdna.bdna_model_string_free(output)

    def close(self):
        if getattr(self, "_ptr", None):
            _bdna.bdna_model_tokenizer_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()

__all__ = ["Tensor", "Graph", "Value", "BDNAAllocator", "init_runtime", "shutdown_runtime", "set_backend", "SGD", "Adam", "AMPScaler", "init_process_group", "DistributedDataParallel", "BoundingBox", "Tracker", "KMeans", "KNeighborsClassifier", "GradientBoostingClassifier", "IsolationForest", "Dataset", "DataLoader", "ModelConfig", "GenerationConfig", "NativeModel", "NativeTokenizer"]
