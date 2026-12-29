#!/usr/bin/env python3
"""Pure-Python SPIR-V 1.3 emitter for Helix Vulkan compute kernels (zero glslc SDK!).

Emits:
  1. gemm_f32:     C[M,N] = A[M,K] * B[K,N] (row-major F32)
  2. silu_mul_f32: gate[i] = silu(gate[i]) * up[i]
  3. q4k_matmul:   y[t,row] = dot(Q4_K_row(row), x[t])   (exact 144B GGUF block)
  4. q6k_matmul:   y[t,row] = dot(Q6_K_row(row), x[t])   (exact 210B GGUF block)
  5. q8_0_matmul:  y[t,row] = dot(Q8_0_row(row), x[t])   (exact 34B  GGUF block)

Uses BufferBlock/Uniform (core SPIR-V 1.0-1.4, zero extensions!) and
GLSL.std.450 UnpackHalf2x16 for exact IEEE FP16 scale/min decoding.
"""
import struct
import sys

MAGIC = 0x07230203
VERSION_1_3 = 0x00010300

OpCapability = 17
OpExtInstImport = 11
OpExtInst = 12
OpMemoryModel = 14
OpEntryPoint = 15
OpExecutionMode = 16
OpDecorate = 71
OpMemberDecorate = 72
OpTypeVoid = 19
OpTypeBool = 20
OpTypeInt = 21
OpTypeFloat = 22
OpTypeVector = 23
OpTypeArray = 28
OpTypeRuntimeArray = 29
OpControlBarrier = 224
OpTypeStruct = 30
OpTypePointer = 32
OpTypeFunction = 33
OpConstant = 43
OpVariable = 59
OpFunction = 54
OpFunctionEnd = 56
OpLabel = 248
OpBranch = 249
OpBranchConditional = 250
OpReturn = 253
OpLoopMerge = 246
OpSelectionMerge = 247
OpAccessChain = 65
OpLoad = 61
OpStore = 62
OpCompositeExtract = 81
OpIAdd = 128
OpISub = 130
OpIMul = 132
OpShiftRightLogical = 194
OpShiftLeftLogical = 196
OpBitwiseOr = 197
OpBitwiseAnd = 199
OpULessThan = 176
OpConvertUToF = 112
OpConvertSToF = 111
OpFAdd = 129
OpFSub = 131
OpFMul = 133
OpFDiv = 136
OpFNegate = 127
OpSelect = 169
OpPhi = 245

CapShader = 1
AddrLogical = 0
MemGLSL450 = 1
ExecGLCompute = 5
ModeLocalSize = 17
SCUniform = 2
SCWorkgroup = 4
SCInput = 1
SCPushConstant = 9
DecBlock = 2
DecBufferBlock = 3
DecArrayStride = 6
DecBuiltIn = 11
DecDescriptorSet = 34
DecBinding = 33
DecOffset = 35
DecNonWritable = 24
BI_GlobalInvocationId = 28
BI_WorkGroupId = 26
BI_LocalInvocationIndex = 29
ScopeWorkgroup = 2
SemWorkgroupAcqRel = 0x0108
GLSL_Exp = 27
GLSL_InverseSqrt = 32
GLSL_UnpackHalf2x16 = 62


def encode_str(s):
    b = s.encode("ascii") + b"\x00"
    while len(b) % 4 != 0:
        b += b"\x00"
    return list(struct.unpack(f"<{len(b)//4}I", b))


class Spv:
    def __init__(self):
        self.next_id = 1
        self.caps = []
        self.exts = []
        self.mem = []
        self.entries = []
        self.modes = []
        self.decos = []
        self.types = []
        self.funcs = []
        self._u32_cache = {}
        self._f32_cache = {}

    def id(self):
        i = self.next_id
        self.next_id += 1
        return i

    def op(self, section, opcode, *words):
        section.append(((len(words) + 1) << 16) | opcode)
        section.extend(words)

    def uconst(self, t_u32, val):
        v = val & 0xFFFFFFFF
        if v not in self._u32_cache:
            cid = self.id()
            self.op(self.types, OpConstant, t_u32, cid, v)
            self._u32_cache[v] = cid
        return self._u32_cache[v]

    def fconst(self, t_f32, val):
        bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
        if bits not in self._f32_cache:
            cid = self.id()
            self.op(self.types, OpConstant, t_f32, cid, bits)
            self._f32_cache[bits] = cid
        return self._f32_cache[bits]

    def build(self):
        header = [MAGIC, VERSION_1_3, 0, self.next_id, 0]
        return header + self.caps + self.exts + self.mem + self.entries + self.modes + self.decos + self.types + self.funcs


class QMatCtx:
    """Helper for building byte-exact GGUF quantized matmul SPIR-V shaders.
    Bindings: 0 = uint w_u32[], 1 = float x[], 2 = float y[].
    Push constants: { uint rows; uint cols; uint n_tok; }.
    Dispatch: (ceil(rows/64), n_tok, 1); local_size = (64, 1, 1).
    """
    def __init__(self):
        s = Spv()
        self.s = s
        s.op(s.caps, OpCapability, CapShader)
        self.ext = s.id(); s.op(s.exts, OpExtInstImport, self.ext, *encode_str("GLSL.std.450"))
        s.op(s.mem, OpMemoryModel, AddrLogical, MemGLSL450)

        self.t_void = s.id(); s.op(s.types, OpTypeVoid, self.t_void)
        self.t_fn = s.id(); s.op(s.types, OpTypeFunction, self.t_fn, self.t_void)
        self.t_bool = s.id(); s.op(s.types, OpTypeBool, self.t_bool)
        self.t_u32 = s.id(); s.op(s.types, OpTypeInt, self.t_u32, 32, 0)
        self.t_f32 = s.id(); s.op(s.types, OpTypeFloat, self.t_f32, 32)
        self.t_v2f = s.id(); s.op(s.types, OpTypeVector, self.t_v2f, self.t_f32, 2)
        self.t_v3u = s.id(); s.op(s.types, OpTypeVector, self.t_v3u, self.t_u32, 3)

        t_ru = s.id(); s.op(s.types, OpTypeRuntimeArray, t_ru, self.t_u32)
        s.op(s.decos, OpDecorate, t_ru, DecArrayStride, 4)
        t_bu = s.id(); s.op(s.types, OpTypeStruct, t_bu, t_ru)
        s.op(s.decos, OpDecorate, t_bu, DecBufferBlock)
        s.op(s.decos, OpMemberDecorate, t_bu, 0, DecOffset, 0)

        t_rf = s.id(); s.op(s.types, OpTypeRuntimeArray, t_rf, self.t_f32)
        s.op(s.decos, OpDecorate, t_rf, DecArrayStride, 4)
        t_bf = s.id(); s.op(s.types, OpTypeStruct, t_bf, t_rf)
        s.op(s.decos, OpDecorate, t_bf, DecBufferBlock)
        s.op(s.decos, OpMemberDecorate, t_bf, 0, DecOffset, 0)

        t_pc = s.id(); s.op(s.types, OpTypeStruct, t_pc, self.t_u32, self.t_u32, self.t_u32)
        s.op(s.decos, OpDecorate, t_pc, DecBlock)
        s.op(s.decos, OpMemberDecorate, t_pc, 0, DecOffset, 0)
        s.op(s.decos, OpMemberDecorate, t_pc, 1, DecOffset, 4)
        s.op(s.decos, OpMemberDecorate, t_pc, 2, DecOffset, 8)

        pt_bu = s.id(); s.op(s.types, OpTypePointer, pt_bu, SCUniform, t_bu)
        self.pt_u = s.id(); s.op(s.types, OpTypePointer, self.pt_u, SCUniform, self.t_u32)
        pt_bf = s.id(); s.op(s.types, OpTypePointer, pt_bf, SCUniform, t_bf)
        self.pt_f = s.id(); s.op(s.types, OpTypePointer, self.pt_f, SCUniform, self.t_f32)
        pt_pc = s.id(); s.op(s.types, OpTypePointer, pt_pc, SCPushConstant, t_pc)
        pt_pcu = s.id(); s.op(s.types, OpTypePointer, pt_pcu, SCPushConstant, self.t_u32)
        pt_gid = s.id(); s.op(s.types, OpTypePointer, pt_gid, SCInput, self.t_v3u)

        self.v_w = s.id(); s.op(s.types, OpVariable, pt_bu, self.v_w, SCUniform)
        self.v_x = s.id(); s.op(s.types, OpVariable, pt_bf, self.v_x, SCUniform)
        self.v_y = s.id(); s.op(s.types, OpVariable, pt_bf, self.v_y, SCUniform)
        self.v_pc = s.id(); s.op(s.types, OpVariable, pt_pc, self.v_pc, SCPushConstant)
        self.v_gid = s.id(); s.op(s.types, OpVariable, pt_gid, self.v_gid, SCInput)

        s.op(s.decos, OpDecorate, self.v_w, DecDescriptorSet, 0)
        s.op(s.decos, OpDecorate, self.v_w, DecBinding, 0)
        s.op(s.decos, OpDecorate, self.v_w, DecNonWritable)
        s.op(s.decos, OpDecorate, self.v_x, DecDescriptorSet, 0)
        s.op(s.decos, OpDecorate, self.v_x, DecBinding, 1)
        s.op(s.decos, OpDecorate, self.v_x, DecNonWritable)
        s.op(s.decos, OpDecorate, self.v_y, DecDescriptorSet, 0)
        s.op(s.decos, OpDecorate, self.v_y, DecBinding, 2)
        s.op(s.decos, OpDecorate, self.v_gid, DecBuiltIn, BI_GlobalInvocationId)

        self.c0 = s.uconst(self.t_u32, 0)
        self.c1 = s.uconst(self.t_u32, 1)
        self.c2 = s.uconst(self.t_u32, 2)
        self.c3 = s.uconst(self.t_u32, 3)
        self.c8 = s.uconst(self.t_u32, 8)
        self.c16 = s.uconst(self.t_u32, 16)
        self.c255 = s.uconst(self.t_u32, 0xFF)
        self.c15 = s.uconst(self.t_u32, 0x0F)
        self.c63 = s.uconst(self.t_u32, 63)
        self.cf0 = s.fconst(self.t_f32, 0.0)
        self.pt_pcu = pt_pcu

    def uadd(self, a, b):
        r = self.s.id(); self.s.op(self.s.funcs, OpIAdd, self.t_u32, r, a, b); return r
    def umul(self, a, b):
        r = self.s.id(); self.s.op(self.s.funcs, OpIMul, self.t_u32, r, a, b); return r
    def ushr(self, a, b):
        r = self.s.id(); self.s.op(self.s.funcs, OpShiftRightLogical, self.t_u32, r, a, b); return r
    def ushl(self, a, b):
        r = self.s.id(); self.s.op(self.s.funcs, OpShiftLeftLogical, self.t_u32, r, a, b); return r
    def uand(self, a, b):
        r = self.s.id(); self.s.op(self.s.funcs, OpBitwiseAnd, self.t_u32, r, a, b); return r
    def uor(self, a, b):
        r = self.s.id(); self.s.op(self.s.funcs, OpBitwiseOr, self.t_u32, r, a, b); return r
    def fadd(self, a, b):
        r = self.s.id(); self.s.op(self.s.funcs, OpFAdd, self.t_f32, r, a, b); return r
    def fsub(self, a, b):
        r = self.s.id(); self.s.op(self.s.funcs, OpFSub, self.t_f32, r, a, b); return r
    def fmul(self, a, b):
        r = self.s.id(); self.s.op(self.s.funcs, OpFMul, self.t_f32, r, a, b); return r
    def utof(self, a):
        r = self.s.id(); self.s.op(self.s.funcs, OpConvertUToF, self.t_f32, r, a); return r
    def uconst(self, v):
        return self.s.uconst(self.t_u32, v)
    def fconst(self, v):
        return self.s.fconst(self.t_f32, v)

    def load_w_u32(self, word_idx):
        p = self.s.id(); self.s.op(self.s.funcs, OpAccessChain, self.pt_u, p, self.v_w, self.c0, word_idx)
        w = self.s.id(); self.s.op(self.s.funcs, OpLoad, self.t_u32, w, p)
        return w

    def extract_byte(self, word, byte_pos):
        if byte_pos == 0:
            return self.uand(word, self.c255)
        sh = self.uconst(byte_pos * 8)
        return self.uand(self.ushr(word, sh), self.c255)

    def unpack_f16_pair(self, u32_word):
        v2 = self.s.id(); self.s.op(self.s.funcs, OpExtInst, self.t_v2f, v2, self.ext, GLSL_UnpackHalf2x16, u32_word)
        f0 = self.s.id(); self.s.op(self.s.funcs, OpCompositeExtract, self.t_f32, f0, v2, 0)
        f1 = self.s.id(); self.s.op(self.s.funcs, OpCompositeExtract, self.t_f32, f1, v2, 1)
        return f0, f1

    def load_w_byte(self, byte_off):
        wi = self.ushr(byte_off, self.c2)
        bi = self.uand(byte_off, self.c3)
        sh = self.ushl(bi, self.c3)
        p = self.s.id(); self.s.op(self.s.funcs, OpAccessChain, self.pt_u, p, self.v_w, self.c0, wi)
        w = self.s.id(); self.s.op(self.s.funcs, OpLoad, self.t_u32, w, p)
        return self.uand(self.ushr(w, sh), self.c255)

    def load_w_f16(self, byte_off):
        lo = self.load_w_byte(byte_off)
        hi = self.load_w_byte(self.uadd(byte_off, self.c1))
        h = self.uor(lo, self.ushl(hi, self.c8))
        v2 = self.s.id(); self.s.op(self.s.funcs, OpExtInst, self.t_v2f, v2, self.ext, GLSL_UnpackHalf2x16, h)
        f = self.s.id(); self.s.op(self.s.funcs, OpCompositeExtract, self.t_f32, f, v2, 0)
        return f

    def load_w_i8f(self, byte_off):
        u = self.load_w_byte(byte_off)
        # sign extend 8-bit unsigned [0..255] -> float [-128..127]
        fu = self.utof(u)
        c128 = self.uconst(128)
        cond = self.s.id(); self.s.op(self.s.funcs, OpULessThan, self.t_bool, cond, u, c128)
        neg = self.fsub(fu, self.fconst(256.0))
        r = self.s.id(); self.s.op(self.s.funcs, OpSelect, self.t_f32, r, cond, fu, neg)
        return r

    def load_x(self, idx):
        p = self.s.id(); self.s.op(self.s.funcs, OpAccessChain, self.pt_f, p, self.v_x, self.c0, idx)
        v = self.s.id(); self.s.op(self.s.funcs, OpLoad, self.t_f32, v, p)
        return v

    def store_y(self, idx, val):
        p = self.s.id(); self.s.op(self.s.funcs, OpAccessChain, self.pt_f, p, self.v_y, self.c0, idx)
        self.s.op(self.s.funcs, OpStore, p, val)

    def emit_kernel(self, body_fn):
        s = self.s
        fn = s.id()
        s.op(s.entries, OpEntryPoint, ExecGLCompute, fn, *encode_str("main"), self.v_gid)
        s.op(s.modes, OpExecutionMode, fn, ModeLocalSize, 64, 1, 1)

        lbl_entry = s.id()
        lbl_work = s.id()
        lbl_exit = s.id()
        s.op(s.funcs, OpFunction, self.t_void, fn, 0, self.t_fn)
        s.op(s.funcs, OpLabel, lbl_entry)

        gid = s.id(); s.op(s.funcs, OpLoad, self.t_v3u, gid, self.v_gid)
        row = s.id(); s.op(s.funcs, OpCompositeExtract, self.t_u32, row, gid, 0)
        tok = s.id(); s.op(s.funcs, OpCompositeExtract, self.t_u32, tok, gid, 1)

        pr = s.id(); s.op(s.funcs, OpAccessChain, self.pt_pcu, pr, self.v_pc, self.c0)
        rows = s.id(); s.op(s.funcs, OpLoad, self.t_u32, rows, pr)
        pc_ = s.id(); s.op(s.funcs, OpAccessChain, self.pt_pcu, pc_, self.v_pc, self.c1)
        cols = s.id(); s.op(s.funcs, OpLoad, self.t_u32, cols, pc_)

        ok = s.id(); s.op(s.funcs, OpULessThan, self.t_bool, ok, row, rows)
        s.op(s.funcs, OpSelectionMerge, lbl_exit, 0)
        s.op(s.funcs, OpBranchConditional, ok, lbl_work, lbl_exit)

        s.op(s.funcs, OpLabel, lbl_work)
        val = body_fn(self, row, tok, rows, cols)
        y_idx = self.uadd(self.umul(tok, rows), row)
        self.store_y(y_idx, val)
        s.op(s.funcs, OpBranch, lbl_exit)

        s.op(s.funcs, OpLabel, lbl_exit)
        s.op(s.funcs, OpReturn)
        s.op(s.funcs, OpFunctionEnd)
        return s.build()


def emit_q4k_matmul():
    """Cooperative 32-thread coalesced GGUF Q4_K matmul (Helix 5.0 Milestone B).

    Exact layout: 144 bytes = 36 uint32 words / 256 elems (ALWAYS 4-byte aligned):
      word  0:     fp16 d (lo16) | fp16 dmin (hi16)
      words 1..3:  uint8 scales[12]
      words 4..35: uint8 qs[128] (32 uint32 words!)

    Dispatch: (rows, n_tok, 1), local_size = (32, 1, 1).
    Thread tid (0..31) owns uint32 word qs[tid] across every block b=0..nb-1:
      - j = tid >> 3  (group 0..3)
      - l = tid & 7   (word 0..7 -> 4 low + 4 high weights)
      -> 100% coalesced 128-byte burst read per Q4_K block!
      -> 64x more workgroups than 1-thread-per-row (saturates all GT2 EUs)!
      -> Tiny SPIR-V (zero register spill) + ONE barrier per output element!
    """
    s = Spv()
    s.op(s.caps, OpCapability, CapShader)
    ext = s.id(); s.op(s.exts, OpExtInstImport, ext, *encode_str("GLSL.std.450"))
    s.op(s.mem, OpMemoryModel, AddrLogical, MemGLSL450)

    t_void = s.id(); s.op(s.types, OpTypeVoid, t_void)
    t_fn = s.id(); s.op(s.types, OpTypeFunction, t_fn, t_void)
    t_bool = s.id(); s.op(s.types, OpTypeBool, t_bool)
    t_u32 = s.id(); s.op(s.types, OpTypeInt, t_u32, 32, 0)
    t_f32 = s.id(); s.op(s.types, OpTypeFloat, t_f32, 32)
    t_v2f = s.id(); s.op(s.types, OpTypeVector, t_v2f, t_f32, 2)
    t_v3u = s.id(); s.op(s.types, OpTypeVector, t_v3u, t_u32, 3)

    c32 = s.uconst(t_u32, 32)
    t_sharr = s.id(); s.op(s.types, OpTypeArray, t_sharr, t_f32, c32)

    t_ru = s.id(); s.op(s.types, OpTypeRuntimeArray, t_ru, t_u32)
    s.op(s.decos, OpDecorate, t_ru, DecArrayStride, 4)
    t_bu = s.id(); s.op(s.types, OpTypeStruct, t_bu, t_ru)
    s.op(s.decos, OpDecorate, t_bu, DecBufferBlock)
    s.op(s.decos, OpMemberDecorate, t_bu, 0, DecOffset, 0)

    t_rf = s.id(); s.op(s.types, OpTypeRuntimeArray, t_rf, t_f32)
    s.op(s.decos, OpDecorate, t_rf, DecArrayStride, 4)
    t_bf = s.id(); s.op(s.types, OpTypeStruct, t_bf, t_rf)
    s.op(s.decos, OpDecorate, t_bf, DecBufferBlock)
    s.op(s.decos, OpMemberDecorate, t_bf, 0, DecOffset, 0)

    t_pc = s.id(); s.op(s.types, OpTypeStruct, t_pc, t_u32, t_u32, t_u32)
    s.op(s.decos, OpDecorate, t_pc, DecBlock)
    for i in range(3): s.op(s.decos, OpMemberDecorate, t_pc, i, DecOffset, i * 4)

    pt_bu = s.id(); s.op(s.types, OpTypePointer, pt_bu, SCUniform, t_bu)
    pt_u  = s.id(); s.op(s.types, OpTypePointer, pt_u,  SCUniform, t_u32)
    pt_bf = s.id(); s.op(s.types, OpTypePointer, pt_bf, SCUniform, t_bf)
    pt_f  = s.id(); s.op(s.types, OpTypePointer, pt_f,  SCUniform, t_f32)
    pt_pc = s.id(); s.op(s.types, OpTypePointer, pt_pc, SCPushConstant, t_pc)
    pt_pcu= s.id(); s.op(s.types, OpTypePointer, pt_pcu,SCPushConstant, t_u32)
    pt_wg = s.id(); s.op(s.types, OpTypePointer, pt_wg, SCInput, t_v3u)
    pt_li = s.id(); s.op(s.types, OpTypePointer, pt_li, SCInput, t_u32)
    pt_sh = s.id(); s.op(s.types, OpTypePointer, pt_sh, SCWorkgroup, t_sharr)
    pt_shf= s.id(); s.op(s.types, OpTypePointer, pt_shf,SCWorkgroup, t_f32)

    v_w  = s.id(); s.op(s.types, OpVariable, pt_bu, v_w, SCUniform)
    v_x  = s.id(); s.op(s.types, OpVariable, pt_bf, v_x, SCUniform)
    v_y  = s.id(); s.op(s.types, OpVariable, pt_bf, v_y, SCUniform)
    v_pc = s.id(); s.op(s.types, OpVariable, pt_pc, v_pc, SCPushConstant)
    v_wg = s.id(); s.op(s.types, OpVariable, pt_wg, v_wg, SCInput)
    v_li = s.id(); s.op(s.types, OpVariable, pt_li, v_li, SCInput)
    v_sh = s.id(); s.op(s.types, OpVariable, pt_sh, v_sh, SCWorkgroup)

    s.op(s.decos, OpDecorate, v_w, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, v_w, DecBinding, 0); s.op(s.decos, OpDecorate, v_w, DecNonWritable)
    s.op(s.decos, OpDecorate, v_x, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, v_x, DecBinding, 1); s.op(s.decos, OpDecorate, v_x, DecNonWritable)
    s.op(s.decos, OpDecorate, v_y, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, v_y, DecBinding, 2)
    s.op(s.decos, OpDecorate, v_wg, DecBuiltIn, BI_WorkGroupId)
    s.op(s.decos, OpDecorate, v_li, DecBuiltIn, BI_LocalInvocationIndex)

    c0 = s.uconst(t_u32, 0); c1 = s.uconst(t_u32, 1); c2 = s.uconst(t_u32, 2); c3 = s.uconst(t_u32, 3)
    c4 = s.uconst(t_u32, 4); c6 = s.uconst(t_u32, 6); c7 = s.uconst(t_u32, 7); c8 = s.uconst(t_u32, 8)
    c15 = s.uconst(t_u32, 15); c16 = s.uconst(t_u32, 16); c24 = s.uconst(t_u32, 24)
    c36 = s.uconst(t_u32, 36); c63 = s.uconst(t_u32, 63); c255 = s.uconst(t_u32, 255)
    cf0 = s.fconst(t_f32, 0.0)

    def binop(op, ty, a, b):
        r = s.id(); s.op(s.funcs, op, ty, r, a, b); return r
    def uadd(a, b): return binop(OpIAdd, t_u32, a, b)
    def umul(a, b): return binop(OpIMul, t_u32, a, b)
    def ushr(a, b): return binop(OpShiftRightLogical, t_u32, a, b)
    def ushl(a, b): return binop(OpShiftLeftLogical, t_u32, a, b)
    def uand(a, b): return binop(OpBitwiseAnd, t_u32, a, b)
    def uor(a, b):  return binop(OpBitwiseOr, t_u32, a, b)
    def fadd(a, b): return binop(OpFAdd, t_f32, a, b)
    def fsub(a, b): return binop(OpFSub, t_f32, a, b)
    def fmul(a, b): return binop(OpFMul, t_f32, a, b)
    def utof(a):    r = s.id(); s.op(s.funcs, OpConvertUToF, t_f32, r, a); return r
    def ldu(wi):
        p = s.id(); s.op(s.funcs, OpAccessChain, pt_u, p, v_w, c0, wi)
        w = s.id(); s.op(s.funcs, OpLoad, t_u32, w, p); return w
    def ldx(xi):
        p = s.id(); s.op(s.funcs, OpAccessChain, pt_f, p, v_x, c0, xi)
        v = s.id(); s.op(s.funcs, OpLoad, t_f32, v, p); return v
    def extb(w, bp):
        if bp == 0: return uand(w, c255)
        return uand(ushr(w, s.uconst(t_u32, bp * 8)), c255)

    fn = s.id()
    s.op(s.entries, OpEntryPoint, ExecGLCompute, fn, *encode_str("main"), v_wg, v_li)
    s.op(s.modes, OpExecutionMode, fn, ModeLocalSize, 32, 1, 1)

    l_entry = s.id(); l_bh = s.id(); l_bb = s.id(); l_bc = s.id(); l_be = s.id()
    l_r0 = s.id(); l_rh = s.id(); l_rb = s.id(); l_rc = s.id(); l_re = s.id(); l_exit = s.id()

    s.op(s.funcs, OpFunction, t_void, fn, 0, t_fn)
    s.op(s.funcs, OpLabel, l_entry)
    wg = s.id(); s.op(s.funcs, OpLoad, t_v3u, wg, v_wg)
    row = s.id(); s.op(s.funcs, OpCompositeExtract, t_u32, row, wg, 0)
    tok = s.id(); s.op(s.funcs, OpCompositeExtract, t_u32, tok, wg, 1)
    tid = s.id(); s.op(s.funcs, OpLoad, t_u32, tid, v_li)

    pr = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pr, v_pc, c0); rows = s.id(); s.op(s.funcs, OpLoad, t_u32, rows, pr)
    pc_ = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pc_, v_pc, c1); cols = s.id(); s.op(s.funcs, OpLoad, t_u32, cols, pc_)

    nb = ushr(cols, c8)
    row_words = umul(umul(row, nb), c36)
    x_base = umul(tok, cols)

    # Precompute lane offsets: j = tid >> 3 (0..3), l = tid & 7 (0..7)
    j = ushr(tid, c3)
    l = uand(tid, c7)
    # x_lane_off = j*64 + l*4 = (j<<6) + (l<<2)
    x_lane_off = uadd(ushl(j, c6), ushl(l, c2))
    # q_lane_off = 4 + tid
    q_lane_off = uadd(c4, tid)
    # is_hi = (j >= 2), i.e., (j >> 1) != 0
    is_hi = s.id(); s.op(s.funcs, OpULessThan, t_bool, is_hi, c1, j) # 1 < j  <=> j >= 2
    jm2 = uand(j, c1) # j - 2 when j >= 2 (0 or 1), or j when j < 2

    s.op(s.funcs, OpBranch, l_bh)

    s.op(s.funcs, OpLabel, l_bh)
    b_phi = s.id(); acc_phi = s.id(); b_next = s.id(); acc_next = s.id()
    s.op(s.funcs, OpPhi, t_u32, b_phi, c0, l_entry, b_next, l_bc)
    s.op(s.funcs, OpPhi, t_f32, acc_phi, cf0, l_entry, acc_next, l_bc)
    bok = s.id(); s.op(s.funcs, OpULessThan, t_bool, bok, b_phi, nb)
    s.op(s.funcs, OpLoopMerge, l_be, l_bc, 0)
    s.op(s.funcs, OpBranchConditional, bok, l_bb, l_be)

    s.op(s.funcs, OpLabel, l_bb)
    woff = uadd(row_words, umul(b_phi, c36))
    ddw = ldu(woff)
    v2 = s.id(); s.op(s.funcs, OpExtInst, t_v2f, v2, ext, GLSL_UnpackHalf2x16, ddw)
    d = s.id(); s.op(s.funcs, OpCompositeExtract, t_f32, d, v2, 0)
    dmin = s.id(); s.op(s.funcs, OpCompositeExtract, t_f32, dmin, v2, 1)

    sw0 = ldu(uadd(woff, c1))
    sw1 = ldu(uadd(woff, c2))
    sw2 = ldu(uadd(woff, c3))

    # Branchless select of (sw0_byte_for_2j, sw0_byte_for_2j+1) using jm2 in {0,1}
    sh_jm2 = ushl(jm2, c4) # 0 or 16
    s0_lo = uand(ushr(sw0, sh_jm2), c255)          # sb[0] or sb[2]
    s0_hi = uand(ushr(sw0, uadd(sh_jm2, c8)), c255)# sb[1] or sb[3]
    s1_lo = uand(ushr(sw1, sh_jm2), c255)          # sb[4] or sb[6]
    s1_hi = uand(ushr(sw1, uadd(sh_jm2, c8)), c255)# sb[5] or sb[7]
    s2_lo = uand(ushr(sw2, sh_jm2), c255)          # sb[8] or sb[10]
    s2_hi = uand(ushr(sw2, uadd(sh_jm2, c8)), c255)# sb[9] or sb[11]

    # When j < 2 (is0,is1 in 0..3): sc = s0 & 63, m = s1 & 63
    # When j >= 2 (is0,is1 in 4..7): sc = (s2 & 15) | ((s0 >> 6) << 4), m = (s2 >> 4) | ((s1 >> 6) << 4)
    sc1_a = uand(s0_lo, c63); m1_a = uand(s1_lo, c63)
    sc2_a = uand(s0_hi, c63); m2_a = uand(s1_hi, c63)
    sc1_b = uor(uand(s2_lo, c15), ushl(ushr(s0_lo, c6), c4))
    m1_b  = uor(ushr(s2_lo, c4), ushl(ushr(s1_lo, c6), c4))
    sc2_b = uor(uand(s2_hi, c15), ushl(ushr(s0_hi, c6), c4))
    m2_b  = uor(ushr(s2_hi, c4), ushl(ushr(s1_hi, c6), c4))

    sc1 = s.id(); s.op(s.funcs, OpSelect, t_u32, sc1, is_hi, sc1_b, sc1_a)
    m1  = s.id(); s.op(s.funcs, OpSelect, t_u32, m1,  is_hi, m1_b,  m1_a)
    sc2 = s.id(); s.op(s.funcs, OpSelect, t_u32, sc2, is_hi, sc2_b, sc2_a)
    m2  = s.id(); s.op(s.funcs, OpSelect, t_u32, m2,  is_hi, m2_b,  m2_a)

    d1  = fmul(d, utof(sc1)); mm1 = fmul(dmin, utof(m1))
    d2  = fmul(d, utof(sc2)); mm2 = fmul(dmin, utof(m2))

    # ONE coalesced uint32 load across all 32 threads in the workgroup!
    qw = ldu(uadd(woff, q_lane_off))
    lx = uadd(uadd(x_base, ushl(b_phi, c8)), x_lane_off)

    sum1 = cf0; sum2 = cf0; sx1 = cf0; sx2 = cf0
    for k in range(4):
        qb = extb(qw, k)
        ql = utof(uand(qb, c15))
        qh = utof(ushr(qb, c4))
        x1 = ldx(uadd(lx, s.uconst(t_u32, k)))
        x2 = ldx(uadd(lx, s.uconst(t_u32, 32 + k)))
        sum1 = fadd(sum1, fmul(ql, x1)); sx1 = fadd(sx1, x1)
        sum2 = fadd(sum2, fmul(qh, x2)); sx2 = fadd(sx2, x2)
    g1 = fsub(fmul(d1, sum1), fmul(mm1, sx1))
    g2 = fsub(fmul(d2, sum2), fmul(mm2, sx2))
    s.op(s.funcs, OpFAdd, t_f32, acc_next, acc_phi, fadd(g1, g2))
    s.op(s.funcs, OpBranch, l_bc)

    s.op(s.funcs, OpLabel, l_bc)
    s.op(s.funcs, OpIAdd, t_u32, b_next, b_phi, c1)
    s.op(s.funcs, OpBranch, l_bh)

    # ONE shared-memory barrier + reduction across the 32 lanes!
    s.op(s.funcs, OpLabel, l_be)
    psh = s.id(); s.op(s.funcs, OpAccessChain, pt_shf, psh, v_sh, tid)
    s.op(s.funcs, OpStore, psh, acc_phi)
    s.op(s.funcs, OpControlBarrier, s.uconst(t_u32, ScopeWorkgroup),
         s.uconst(t_u32, ScopeWorkgroup), s.uconst(t_u32, SemWorkgroupAcqRel))

    is_t0 = s.id(); s.op(s.funcs, OpULessThan, t_bool, is_t0, tid, c1)
    s.op(s.funcs, OpSelectionMerge, l_exit, 0)
    s.op(s.funcs, OpBranchConditional, is_t0, l_r0, l_exit)

    s.op(s.funcs, OpLabel, l_r0)
    s.op(s.funcs, OpBranch, l_rh)

    s.op(s.funcs, OpLabel, l_rh)
    r_phi = s.id(); s_phi = s.id(); r_next = s.id(); s_next = s.id()
    s.op(s.funcs, OpPhi, t_u32, r_phi, c0, l_r0, r_next, l_rc)
    s.op(s.funcs, OpPhi, t_f32, s_phi, cf0, l_r0, s_next, l_rc)
    rok = s.id(); s.op(s.funcs, OpULessThan, t_bool, rok, r_phi, c32)
    s.op(s.funcs, OpLoopMerge, l_re, l_rc, 0)
    s.op(s.funcs, OpBranchConditional, rok, l_rb, l_re)

    s.op(s.funcs, OpLabel, l_rb)
    ps = s.id(); s.op(s.funcs, OpAccessChain, pt_shf, ps, v_sh, r_phi)
    sv = s.id(); s.op(s.funcs, OpLoad, t_f32, sv, ps)
    s.op(s.funcs, OpFAdd, t_f32, s_next, s_phi, sv)
    s.op(s.funcs, OpBranch, l_rc)

    s.op(s.funcs, OpLabel, l_rc)
    s.op(s.funcs, OpIAdd, t_u32, r_next, r_phi, c1)
    s.op(s.funcs, OpBranch, l_rh)

    s.op(s.funcs, OpLabel, l_re)
    y_idx = uadd(umul(tok, rows), row)
    py = s.id(); s.op(s.funcs, OpAccessChain, pt_f, py, v_y, c0, y_idx)
    s.op(s.funcs, OpStore, py, s_phi)
    s.op(s.funcs, OpBranch, l_exit)

    s.op(s.funcs, OpLabel, l_exit)
    s.op(s.funcs, OpReturn)
    s.op(s.funcs, OpFunctionEnd)
    return s.build()


def emit_q6k_matmul():
    """Cooperative 32-thread coalesced GGUF Q6_K matmul (Helix 5.0 Milestone B).

    Exact layout: 210 bytes / 256 elems (safe byte loads; odd blocks are 2-byte aligned):
      [0..127]   uint8 ql[128]
      [128..191] uint8 qh[64]
      [192..207] int8  scales[16]
      [208..209] fp16  d

    Dispatch: (rows, n_tok, 1), local_size = (32, 1, 1).
    Thread tid (0..31) handles l = tid across both 128-element halves:
      - 100% coalesced ql/qh/x reads across all 32 threads
      - Zero inner loop (2 unrolled halves per block)
      - ONE shared-memory barrier + reduction per output element
    """
    s = Spv()
    s.op(s.caps, OpCapability, CapShader)
    ext = s.id(); s.op(s.exts, OpExtInstImport, ext, *encode_str("GLSL.std.450"))
    s.op(s.mem, OpMemoryModel, AddrLogical, MemGLSL450)

    t_void = s.id(); s.op(s.types, OpTypeVoid, t_void)
    t_fn = s.id(); s.op(s.types, OpTypeFunction, t_fn, t_void)
    t_bool = s.id(); s.op(s.types, OpTypeBool, t_bool)
    t_u32 = s.id(); s.op(s.types, OpTypeInt, t_u32, 32, 0)
    t_f32 = s.id(); s.op(s.types, OpTypeFloat, t_f32, 32)
    t_v2f = s.id(); s.op(s.types, OpTypeVector, t_v2f, t_f32, 2)
    t_v3u = s.id(); s.op(s.types, OpTypeVector, t_v3u, t_u32, 3)

    c32 = s.uconst(t_u32, 32)
    t_sharr = s.id(); s.op(s.types, OpTypeArray, t_sharr, t_f32, c32)

    t_ru = s.id(); s.op(s.types, OpTypeRuntimeArray, t_ru, t_u32)
    s.op(s.decos, OpDecorate, t_ru, DecArrayStride, 4)
    t_bu = s.id(); s.op(s.types, OpTypeStruct, t_bu, t_ru)
    s.op(s.decos, OpDecorate, t_bu, DecBufferBlock)
    s.op(s.decos, OpMemberDecorate, t_bu, 0, DecOffset, 0)

    t_rf = s.id(); s.op(s.types, OpTypeRuntimeArray, t_rf, t_f32)
    s.op(s.decos, OpDecorate, t_rf, DecArrayStride, 4)
    t_bf = s.id(); s.op(s.types, OpTypeStruct, t_bf, t_rf)
    s.op(s.decos, OpDecorate, t_bf, DecBufferBlock)
    s.op(s.decos, OpMemberDecorate, t_bf, 0, DecOffset, 0)

    t_pc = s.id(); s.op(s.types, OpTypeStruct, t_pc, t_u32, t_u32, t_u32)
    s.op(s.decos, OpDecorate, t_pc, DecBlock)
    for i in range(3): s.op(s.decos, OpMemberDecorate, t_pc, i, DecOffset, i * 4)

    pt_bu = s.id(); s.op(s.types, OpTypePointer, pt_bu, SCUniform, t_bu)
    pt_u  = s.id(); s.op(s.types, OpTypePointer, pt_u,  SCUniform, t_u32)
    pt_bf = s.id(); s.op(s.types, OpTypePointer, pt_bf, SCUniform, t_bf)
    pt_f  = s.id(); s.op(s.types, OpTypePointer, pt_f,  SCUniform, t_f32)
    pt_pc = s.id(); s.op(s.types, OpTypePointer, pt_pc, SCPushConstant, t_pc)
    pt_pcu= s.id(); s.op(s.types, OpTypePointer, pt_pcu,SCPushConstant, t_u32)
    pt_wg = s.id(); s.op(s.types, OpTypePointer, pt_wg, SCInput, t_v3u)
    pt_li = s.id(); s.op(s.types, OpTypePointer, pt_li, SCInput, t_u32)
    pt_sh = s.id(); s.op(s.types, OpTypePointer, pt_sh, SCWorkgroup, t_sharr)
    pt_shf= s.id(); s.op(s.types, OpTypePointer, pt_shf,SCWorkgroup, t_f32)

    v_w  = s.id(); s.op(s.types, OpVariable, pt_bu, v_w, SCUniform)
    v_x  = s.id(); s.op(s.types, OpVariable, pt_bf, v_x, SCUniform)
    v_y  = s.id(); s.op(s.types, OpVariable, pt_bf, v_y, SCUniform)
    v_pc = s.id(); s.op(s.types, OpVariable, pt_pc, v_pc, SCPushConstant)
    v_wg = s.id(); s.op(s.types, OpVariable, pt_wg, v_wg, SCInput)
    v_li = s.id(); s.op(s.types, OpVariable, pt_li, v_li, SCInput)
    v_sh = s.id(); s.op(s.types, OpVariable, pt_sh, v_sh, SCWorkgroup)

    s.op(s.decos, OpDecorate, v_w, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, v_w, DecBinding, 0); s.op(s.decos, OpDecorate, v_w, DecNonWritable)
    s.op(s.decos, OpDecorate, v_x, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, v_x, DecBinding, 1); s.op(s.decos, OpDecorate, v_x, DecNonWritable)
    s.op(s.decos, OpDecorate, v_y, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, v_y, DecBinding, 2)
    s.op(s.decos, OpDecorate, v_wg, DecBuiltIn, BI_WorkGroupId)
    s.op(s.decos, OpDecorate, v_li, DecBuiltIn, BI_LocalInvocationIndex)

    c0 = s.uconst(t_u32, 0); c1 = s.uconst(t_u32, 1); c2 = s.uconst(t_u32, 2); c3 = s.uconst(t_u32, 3)
    c4 = s.uconst(t_u32, 4); c6 = s.uconst(t_u32, 6); c8 = s.uconst(t_u32, 8)
    c15 = s.uconst(t_u32, 15); c128 = s.uconst(t_u32, 128); c210 = s.uconst(t_u32, 210); c255 = s.uconst(t_u32, 255)
    cf0 = s.fconst(t_f32, 0.0); cf32 = s.fconst(t_f32, 32.0); cf256 = s.fconst(t_f32, 256.0)

    def binop(op, ty, a, b):
        r = s.id(); s.op(s.funcs, op, ty, r, a, b); return r
    def uadd(a, b): return binop(OpIAdd, t_u32, a, b)
    def umul(a, b): return binop(OpIMul, t_u32, a, b)
    def ushr(a, b): return binop(OpShiftRightLogical, t_u32, a, b)
    def ushl(a, b): return binop(OpShiftLeftLogical, t_u32, a, b)
    def uand(a, b): return binop(OpBitwiseAnd, t_u32, a, b)
    def uor(a, b):  return binop(OpBitwiseOr, t_u32, a, b)
    def fadd(a, b): return binop(OpFAdd, t_f32, a, b)
    def fsub(a, b): return binop(OpFSub, t_f32, a, b)
    def fmul(a, b): return binop(OpFMul, t_f32, a, b)
    def utof(a):    r = s.id(); s.op(s.funcs, OpConvertUToF, t_f32, r, a); return r
    def ldb(boff):
        wi = ushr(boff, c2); sh = ushl(uand(boff, c3), c3)
        p = s.id(); s.op(s.funcs, OpAccessChain, pt_u, p, v_w, c0, wi)
        w = s.id(); s.op(s.funcs, OpLoad, t_u32, w, p)
        return uand(ushr(w, sh), c255)
    def ldi8f(boff):
        u = ldb(boff); fu = utof(u)
        cond = s.id(); s.op(s.funcs, OpULessThan, t_bool, cond, u, c128)
        r = s.id(); s.op(s.funcs, OpSelect, t_f32, r, cond, fu, fsub(fu, cf256))
        return r
    def ldf16(boff):
        lo = ldb(boff); hi = ldb(uadd(boff, c1))
        h = uor(lo, ushl(hi, c8))
        v2 = s.id(); s.op(s.funcs, OpExtInst, t_v2f, v2, ext, GLSL_UnpackHalf2x16, h)
        f = s.id(); s.op(s.funcs, OpCompositeExtract, t_f32, f, v2, 0)
        return f
    def ldx(xi):
        p = s.id(); s.op(s.funcs, OpAccessChain, pt_f, p, v_x, c0, xi)
        v = s.id(); s.op(s.funcs, OpLoad, t_f32, v, p); return v

    fn = s.id()
    s.op(s.entries, OpEntryPoint, ExecGLCompute, fn, *encode_str("main"), v_wg, v_li)
    s.op(s.modes, OpExecutionMode, fn, ModeLocalSize, 32, 1, 1)

    l_entry = s.id(); l_bh = s.id(); l_bb = s.id(); l_bc = s.id(); l_be = s.id()
    l_r0 = s.id(); l_rh = s.id(); l_rb = s.id(); l_rc = s.id(); l_re = s.id(); l_exit = s.id()

    s.op(s.funcs, OpFunction, t_void, fn, 0, t_fn)
    s.op(s.funcs, OpLabel, l_entry)
    wg = s.id(); s.op(s.funcs, OpLoad, t_v3u, wg, v_wg)
    row = s.id(); s.op(s.funcs, OpCompositeExtract, t_u32, row, wg, 0)
    tok = s.id(); s.op(s.funcs, OpCompositeExtract, t_u32, tok, wg, 1)
    tid = s.id(); s.op(s.funcs, OpLoad, t_u32, tid, v_li)

    pr = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pr, v_pc, c0); rows = s.id(); s.op(s.funcs, OpLoad, t_u32, rows, pr)
    pc_ = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pc_, v_pc, c1); cols = s.id(); s.op(s.funcs, OpLoad, t_u32, cols, pc_)

    nb = ushr(cols, c8)
    row_bytes = umul(umul(row, nb), c210)
    x_base = umul(tok, cols)
    is_ = ushr(tid, c4) # 0 for tid 0..15, 1 for tid 16..31

    s.op(s.funcs, OpBranch, l_bh)

    s.op(s.funcs, OpLabel, l_bh)
    b_phi = s.id(); acc_phi = s.id(); b_next = s.id(); acc_next = s.id()
    s.op(s.funcs, OpPhi, t_u32, b_phi, c0, l_entry, b_next, l_bc)
    s.op(s.funcs, OpPhi, t_f32, acc_phi, cf0, l_entry, acc_next, l_bc)
    bok = s.id(); s.op(s.funcs, OpULessThan, t_bool, bok, b_phi, nb)
    s.op(s.funcs, OpLoopMerge, l_be, l_bc, 0)
    s.op(s.funcs, OpBranchConditional, bok, l_bb, l_be)

    s.op(s.funcs, OpLabel, l_bb)
    boff = uadd(row_bytes, umul(b_phi, c210))
    d = ldf16(uadd(boff, s.uconst(t_u32, 208)))
    xb = uadd(x_base, ushl(b_phi, c8))

    blk_sum = cf0
    for half in range(2):
        ql_base = uadd(boff, uadd(s.uconst(t_u32, half * 64), tid))
        qh_base = uadd(boff, uadd(s.uconst(t_u32, 128 + half * 32), tid))
        sc_base = uadd(boff, uadd(s.uconst(t_u32, 192 + half * 8), is_))
        xh = uadd(xb, uadd(s.uconst(t_u32, half * 128), tid))

        ql0 = ldb(ql_base)
        ql1 = ldb(uadd(ql_base, c32))
        qhb = ldb(qh_base)

        q1 = fsub(utof(uor(uand(ql0, c15), ushl(uand(qhb, c3), c4))), cf32)
        q2 = fsub(utof(uor(uand(ql1, c15), ushl(uand(ushr(qhb, c2), c3), c4))), cf32)
        q3 = fsub(utof(uor(ushr(ql0, c4), ushl(uand(ushr(qhb, c4), c3), c4))), cf32)
        q4 = fsub(utof(uor(ushr(ql1, c4), ushl(uand(ushr(qhb, c6), c3), c4))), cf32)

        s0 = ldi8f(sc_base)
        s2 = ldi8f(uadd(sc_base, c2))
        s4 = ldi8f(uadd(sc_base, c4))
        s6 = ldi8f(uadd(sc_base, c6))

        x0 = ldx(xh)
        x1 = ldx(uadd(xh, c32))
        x2 = ldx(uadd(xh, s.uconst(t_u32, 64)))
        x3 = ldx(uadd(xh, s.uconst(t_u32, 96)))

        hp = fmul(fmul(s0, q1), x0)
        hp = fadd(hp, fmul(fmul(s2, q2), x1))
        hp = fadd(hp, fmul(fmul(s4, q3), x2))
        hp = fadd(hp, fmul(fmul(s6, q4), x3))
        blk_sum = fadd(blk_sum, hp)

    s.op(s.funcs, OpFAdd, t_f32, acc_next, acc_phi, fmul(d, blk_sum))
    s.op(s.funcs, OpBranch, l_bc)

    s.op(s.funcs, OpLabel, l_bc)
    s.op(s.funcs, OpIAdd, t_u32, b_next, b_phi, c1)
    s.op(s.funcs, OpBranch, l_bh)

    s.op(s.funcs, OpLabel, l_be)
    psh = s.id(); s.op(s.funcs, OpAccessChain, pt_shf, psh, v_sh, tid)
    s.op(s.funcs, OpStore, psh, acc_phi)
    s.op(s.funcs, OpControlBarrier, s.uconst(t_u32, ScopeWorkgroup),
         s.uconst(t_u32, ScopeWorkgroup), s.uconst(t_u32, SemWorkgroupAcqRel))

    is_t0 = s.id(); s.op(s.funcs, OpULessThan, t_bool, is_t0, tid, c1)
    s.op(s.funcs, OpSelectionMerge, l_exit, 0)
    s.op(s.funcs, OpBranchConditional, is_t0, l_r0, l_exit)

    s.op(s.funcs, OpLabel, l_r0)
    s.op(s.funcs, OpBranch, l_rh)

    s.op(s.funcs, OpLabel, l_rh)
    r_phi = s.id(); s_phi = s.id(); r_next = s.id(); s_next = s.id()
    s.op(s.funcs, OpPhi, t_u32, r_phi, c0, l_r0, r_next, l_rc)
    s.op(s.funcs, OpPhi, t_f32, s_phi, cf0, l_r0, s_next, l_rc)
    rok = s.id(); s.op(s.funcs, OpULessThan, t_bool, rok, r_phi, c32)
    s.op(s.funcs, OpLoopMerge, l_re, l_rc, 0)
    s.op(s.funcs, OpBranchConditional, rok, l_rb, l_re)

    s.op(s.funcs, OpLabel, l_rb)
    ps = s.id(); s.op(s.funcs, OpAccessChain, pt_shf, ps, v_sh, r_phi)
    sv = s.id(); s.op(s.funcs, OpLoad, t_f32, sv, ps)
    s.op(s.funcs, OpFAdd, t_f32, s_next, s_phi, sv)
    s.op(s.funcs, OpBranch, l_rc)

    s.op(s.funcs, OpLabel, l_rc)
    s.op(s.funcs, OpIAdd, t_u32, r_next, r_phi, c1)
    s.op(s.funcs, OpBranch, l_rh)

    s.op(s.funcs, OpLabel, l_re)
    y_idx = uadd(umul(tok, rows), row)
    py = s.id(); s.op(s.funcs, OpAccessChain, pt_f, py, v_y, c0, y_idx)
    s.op(s.funcs, OpStore, py, s_phi)
    s.op(s.funcs, OpBranch, l_exit)

    s.op(s.funcs, OpLabel, l_exit)
    s.op(s.funcs, OpReturn)
    s.op(s.funcs, OpFunctionEnd)
    return s.build()


def emit_q8_0_matmul():
    """Exact GGUF Q8_0 (34 bytes / 32 elems):
    [0..1]  fp16 d
    [2..33] int8 qs[32]
    """
    c = QMatCtx()

    def body(c, row, tok, rows, cols):
        s = c.s
        nb = c.ushr(cols, c.uconst(5)) # cols / 32
        row_bytes = c.umul(c.umul(row, nb), c.uconst(34))
        x_base = c.umul(tok, cols)

        lbl_pre = s.id(); s.op(s.funcs, OpBranch, lbl_pre)
        s.op(s.funcs, OpLabel, lbl_pre)
        lbl_bh = s.id(); lbl_bb = s.id(); lbl_bc = s.id(); lbl_be = s.id()
        s.op(s.funcs, OpBranch, lbl_bh)

        s.op(s.funcs, OpLabel, lbl_bh)
        b_phi = s.id(); acc_phi = s.id(); b_next = s.id(); acc_b_out = s.id()
        s.op(s.funcs, OpPhi, c.t_u32, b_phi, c.c0, lbl_pre, b_next, lbl_bc)
        s.op(s.funcs, OpPhi, c.t_f32, acc_phi, c.cf0, lbl_pre, acc_b_out, lbl_bc)
        ok = s.id(); s.op(s.funcs, OpULessThan, c.t_bool, ok, b_phi, nb)
        s.op(s.funcs, OpLoopMerge, lbl_be, lbl_bc, 0)
        s.op(s.funcs, OpBranchConditional, ok, lbl_bb, lbl_be)

        s.op(s.funcs, OpLabel, lbl_bb)
        boff = c.uadd(row_bytes, c.umul(b_phi, c.uconst(34)))
        d = c.load_w_f16(boff)
        qoff = c.uadd(boff, c.c2)
        xb = c.uadd(x_base, c.ushl(b_phi, c.uconst(5)))

        l_pre = s.id(); s.op(s.funcs, OpBranch, l_pre)
        s.op(s.funcs, OpLabel, l_pre)
        lh = s.id(); lb = s.id(); lc = s.id(); le = s.id()
        s.op(s.funcs, OpBranch, lh)

        s.op(s.funcs, OpLabel, lh)
        l_phi = s.id(); a_phi = s.id(); l_next = s.id(); a_next = s.id()
        s.op(s.funcs, OpPhi, c.t_u32, l_phi, c.c0, l_pre, l_next, lc)
        s.op(s.funcs, OpPhi, c.t_f32, a_phi, c.cf0, l_pre, a_next, lc)
        lok = s.id(); s.op(s.funcs, OpULessThan, c.t_bool, lok, l_phi, c.uconst(32))
        s.op(s.funcs, OpLoopMerge, le, lc, 0)
        s.op(s.funcs, OpBranchConditional, lok, lb, le)

        s.op(s.funcs, OpLabel, lb)
        w = c.load_w_i8f(c.uadd(qoff, l_phi))
        x = c.load_x(c.uadd(xb, l_phi))
        s.op(s.funcs, OpFAdd, c.t_f32, a_next, a_phi, c.fmul(w, x))
        s.op(s.funcs, OpBranch, lc)

        s.op(s.funcs, OpLabel, lc)
        s.op(s.funcs, OpIAdd, c.t_u32, l_next, l_phi, c.c1)
        s.op(s.funcs, OpBranch, lh)

        s.op(s.funcs, OpLabel, le)
        s.op(s.funcs, OpFAdd, c.t_f32, acc_b_out, acc_phi, c.fmul(d, a_phi))
        s.op(s.funcs, OpBranch, lbl_bc)

        s.op(s.funcs, OpLabel, lbl_bc)
        s.op(s.funcs, OpIAdd, c.t_u32, b_next, b_phi, c.c1)
        s.op(s.funcs, OpBranch, lbl_bh)

        s.op(s.funcs, OpLabel, lbl_be)
        return acc_phi

    return c.emit_kernel(body)


def _emit_gemm_f32():
    s = Spv()
    s.op(s.caps, OpCapability, CapShader)
    s.op(s.mem, OpMemoryModel, AddrLogical, MemGLSL450)
    t_void = s.id(); s.op(s.types, OpTypeVoid, t_void)
    t_fn = s.id(); s.op(s.types, OpTypeFunction, t_fn, t_void)
    t_bool = s.id(); s.op(s.types, OpTypeBool, t_bool)
    t_u32 = s.id(); s.op(s.types, OpTypeInt, t_u32, 32, 0)
    t_f32 = s.id(); s.op(s.types, OpTypeFloat, t_f32, 32)
    t_v3u = s.id(); s.op(s.types, OpTypeVector, t_v3u, t_u32, 3)
    t_rarr_f = s.id(); s.op(s.types, OpTypeRuntimeArray, t_rarr_f, t_f32)
    s.op(s.decos, OpDecorate, t_rarr_f, DecArrayStride, 4)
    t_buf = s.id(); s.op(s.types, OpTypeStruct, t_buf, t_rarr_f)
    s.op(s.decos, OpDecorate, t_buf, DecBufferBlock)
    s.op(s.decos, OpMemberDecorate, t_buf, 0, DecOffset, 0)
    t_pc = s.id(); s.op(s.types, OpTypeStruct, t_pc, t_u32, t_u32, t_u32)
    s.op(s.decos, OpDecorate, t_pc, DecBlock)
    for i in range(3): s.op(s.decos, OpMemberDecorate, t_pc, i, DecOffset, i * 4)
    pt_sb = s.id(); s.op(s.types, OpTypePointer, pt_sb, SCUniform, t_buf)
    pt_sbf = s.id(); s.op(s.types, OpTypePointer, pt_sbf, SCUniform, t_f32)
    pt_pc = s.id(); s.op(s.types, OpTypePointer, pt_pc, SCPushConstant, t_pc)
    pt_pcu = s.id(); s.op(s.types, OpTypePointer, pt_pcu, SCPushConstant, t_u32)
    pt_gid = s.id(); s.op(s.types, OpTypePointer, pt_gid, SCInput, t_v3u)
    c0 = s.uconst(t_u32, 0); c1 = s.uconst(t_u32, 1); c2 = s.uconst(t_u32, 2); cf0 = s.fconst(t_f32, 0.0)
    va = s.id(); s.op(s.types, OpVariable, pt_sb, va, SCUniform)
    vb = s.id(); s.op(s.types, OpVariable, pt_sb, vb, SCUniform)
    vc = s.id(); s.op(s.types, OpVariable, pt_sb, vc, SCUniform)
    vp = s.id(); s.op(s.types, OpVariable, pt_pc, vp, SCPushConstant)
    vg = s.id(); s.op(s.types, OpVariable, pt_gid, vg, SCInput)
    s.op(s.decos, OpDecorate, va, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, va, DecBinding, 0); s.op(s.decos, OpDecorate, va, DecNonWritable)
    s.op(s.decos, OpDecorate, vb, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vb, DecBinding, 1); s.op(s.decos, OpDecorate, vb, DecNonWritable)
    s.op(s.decos, OpDecorate, vc, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vc, DecBinding, 2)
    s.op(s.decos, OpDecorate, vg, DecBuiltIn, BI_GlobalInvocationId)
    fn = s.id()
    s.op(s.entries, OpEntryPoint, ExecGLCompute, fn, *encode_str("main"), vg)
    s.op(s.modes, OpExecutionMode, fn, ModeLocalSize, 8, 8, 1)
    le_ = s.id(); lcc = s.id(); lce = s.id(); lx = s.id(); lpre = s.id(); lh = s.id(); lb = s.id(); lc = s.id(); lout = s.id()
    s.op(s.funcs, OpFunction, t_void, fn, 0, t_fn); s.op(s.funcs, OpLabel, le_)
    gid = s.id(); s.op(s.funcs, OpLoad, t_v3u, gid, vg)
    col = s.id(); s.op(s.funcs, OpCompositeExtract, t_u32, col, gid, 0)
    row = s.id(); s.op(s.funcs, OpCompositeExtract, t_u32, row, gid, 1)
    pm = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pm, vp, c0); M = s.id(); s.op(s.funcs, OpLoad, t_u32, M, pm)
    pn = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pn, vp, c1); N = s.id(); s.op(s.funcs, OpLoad, t_u32, N, pn)
    pk = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pk, vp, c2); K = s.id(); s.op(s.funcs, OpLoad, t_u32, K, pk)
    rok = s.id(); s.op(s.funcs, OpULessThan, t_bool, rok, row, M)
    s.op(s.funcs, OpSelectionMerge, lx, 0); s.op(s.funcs, OpBranchConditional, rok, lcc, lx)
    s.op(s.funcs, OpLabel, lcc)
    cok = s.id(); s.op(s.funcs, OpULessThan, t_bool, cok, col, N)
    s.op(s.funcs, OpSelectionMerge, lce, 0); s.op(s.funcs, OpBranchConditional, cok, lpre, lce)
    s.op(s.funcs, OpLabel, lpre)
    rk = s.id(); s.op(s.funcs, OpIMul, t_u32, rk, row, K)
    rn = s.id(); s.op(s.funcs, OpIMul, t_u32, rn, row, N)
    ci = s.id(); s.op(s.funcs, OpIAdd, t_u32, ci, rn, col)
    s.op(s.funcs, OpBranch, lh)
    s.op(s.funcs, OpLabel, lh)
    kp = s.id(); ap = s.id(); kn = s.id(); an = s.id()
    s.op(s.funcs, OpPhi, t_u32, kp, c0, lpre, kn, lc); s.op(s.funcs, OpPhi, t_f32, ap, cf0, lpre, an, lc)
    ok = s.id(); s.op(s.funcs, OpULessThan, t_bool, ok, kp, K)
    s.op(s.funcs, OpLoopMerge, lout, lc, 0); s.op(s.funcs, OpBranchConditional, ok, lb, lout)
    s.op(s.funcs, OpLabel, lb)
    ai = s.id(); s.op(s.funcs, OpIAdd, t_u32, ai, rk, kp)
    pa = s.id(); s.op(s.funcs, OpAccessChain, pt_sbf, pa, va, c0, ai); av = s.id(); s.op(s.funcs, OpLoad, t_f32, av, pa)
    kni = s.id(); s.op(s.funcs, OpIMul, t_u32, kni, kp, N)
    bi = s.id(); s.op(s.funcs, OpIAdd, t_u32, bi, kni, col)
    pb = s.id(); s.op(s.funcs, OpAccessChain, pt_sbf, pb, vb, c0, bi); bv = s.id(); s.op(s.funcs, OpLoad, t_f32, bv, pb)
    pr = s.id(); s.op(s.funcs, OpFMul, t_f32, pr, av, bv); s.op(s.funcs, OpFAdd, t_f32, an, ap, pr)
    s.op(s.funcs, OpBranch, lc)
    s.op(s.funcs, OpLabel, lc); s.op(s.funcs, OpIAdd, t_u32, kn, kp, c1); s.op(s.funcs, OpBranch, lh)
    s.op(s.funcs, OpLabel, lout); pc_p = s.id(); s.op(s.funcs, OpAccessChain, pt_sbf, pc_p, vc, c0, ci); s.op(s.funcs, OpStore, pc_p, ap); s.op(s.funcs, OpBranch, lce)
    s.op(s.funcs, OpLabel, lce); s.op(s.funcs, OpBranch, lx)
    s.op(s.funcs, OpLabel, lx); s.op(s.funcs, OpReturn); s.op(s.funcs, OpFunctionEnd)
    return s.build()


def _emit_silu_mul_f32():
    s = Spv()
    s.op(s.caps, OpCapability, CapShader)
    ext = s.id(); s.op(s.exts, OpExtInstImport, ext, *encode_str("GLSL.std.450"))
    s.op(s.mem, OpMemoryModel, AddrLogical, MemGLSL450)
    t_void = s.id(); s.op(s.types, OpTypeVoid, t_void)
    t_fn = s.id(); s.op(s.types, OpTypeFunction, t_fn, t_void)
    t_bool = s.id(); s.op(s.types, OpTypeBool, t_bool)
    t_u32 = s.id(); s.op(s.types, OpTypeInt, t_u32, 32, 0)
    t_f32 = s.id(); s.op(s.types, OpTypeFloat, t_f32, 32)
    t_v3u = s.id(); s.op(s.types, OpTypeVector, t_v3u, t_u32, 3)
    t_rarr_f = s.id(); s.op(s.types, OpTypeRuntimeArray, t_rarr_f, t_f32)
    s.op(s.decos, OpDecorate, t_rarr_f, DecArrayStride, 4)
    t_buf = s.id(); s.op(s.types, OpTypeStruct, t_buf, t_rarr_f)
    s.op(s.decos, OpDecorate, t_buf, DecBufferBlock); s.op(s.decos, OpMemberDecorate, t_buf, 0, DecOffset, 0)
    t_pc = s.id(); s.op(s.types, OpTypeStruct, t_pc, t_u32)
    s.op(s.decos, OpDecorate, t_pc, DecBlock); s.op(s.decos, OpMemberDecorate, t_pc, 0, DecOffset, 0)
    pt_sb = s.id(); s.op(s.types, OpTypePointer, pt_sb, SCUniform, t_buf)
    pt_sbf = s.id(); s.op(s.types, OpTypePointer, pt_sbf, SCUniform, t_f32)
    pt_pc = s.id(); s.op(s.types, OpTypePointer, pt_pc, SCPushConstant, t_pc)
    pt_pcu = s.id(); s.op(s.types, OpTypePointer, pt_pcu, SCPushConstant, t_u32)
    pt_gid = s.id(); s.op(s.types, OpTypePointer, pt_gid, SCInput, t_v3u)
    c0 = s.uconst(t_u32, 0); cf1 = s.fconst(t_f32, 1.0)
    vg = s.id(); s.op(s.types, OpVariable, pt_sb, vg, SCUniform)
    vu = s.id(); s.op(s.types, OpVariable, pt_sb, vu, SCUniform)
    vp = s.id(); s.op(s.types, OpVariable, pt_pc, vp, SCPushConstant)
    vid = s.id(); s.op(s.types, OpVariable, pt_gid, vid, SCInput)
    s.op(s.decos, OpDecorate, vg, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vg, DecBinding, 0)
    s.op(s.decos, OpDecorate, vu, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vu, DecBinding, 1); s.op(s.decos, OpDecorate, vu, DecNonWritable)
    s.op(s.decos, OpDecorate, vid, DecBuiltIn, BI_GlobalInvocationId)
    fn = s.id()
    s.op(s.entries, OpEntryPoint, ExecGLCompute, fn, *encode_str("main"), vid)
    s.op(s.modes, OpExecutionMode, fn, ModeLocalSize, 64, 1, 1)
    le = s.id(); lw = s.id(); lx = s.id()
    s.op(s.funcs, OpFunction, t_void, fn, 0, t_fn); s.op(s.funcs, OpLabel, le)
    gid = s.id(); s.op(s.funcs, OpLoad, t_v3u, gid, vid)
    idx = s.id(); s.op(s.funcs, OpCompositeExtract, t_u32, idx, gid, 0)
    pn = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pn, vp, c0); N = s.id(); s.op(s.funcs, OpLoad, t_u32, N, pn)
    ok = s.id(); s.op(s.funcs, OpULessThan, t_bool, ok, idx, N)
    s.op(s.funcs, OpSelectionMerge, lx, 0); s.op(s.funcs, OpBranchConditional, ok, lw, lx)
    s.op(s.funcs, OpLabel, lw)
    pg = s.id(); s.op(s.funcs, OpAccessChain, pt_sbf, pg, vg, c0, idx); gv = s.id(); s.op(s.funcs, OpLoad, t_f32, gv, pg)
    pu = s.id(); s.op(s.funcs, OpAccessChain, pt_sbf, pu, vu, c0, idx); uv = s.id(); s.op(s.funcs, OpLoad, t_f32, uv, pu)
    ng = s.id(); s.op(s.funcs, OpFNegate, t_f32, ng, gv)
    ex = s.id(); s.op(s.funcs, OpExtInst, t_f32, ex, ext, GLSL_Exp, ng)
    den = s.id(); s.op(s.funcs, OpFAdd, t_f32, den, cf1, ex)
    sil = s.id(); s.op(s.funcs, OpFDiv, t_f32, sil, gv, den)
    res = s.id(); s.op(s.funcs, OpFMul, t_f32, res, sil, uv)
    s.op(s.funcs, OpStore, pg, res); s.op(s.funcs, OpBranch, lx)
    s.op(s.funcs, OpLabel, lx); s.op(s.funcs, OpReturn); s.op(s.funcs, OpFunctionEnd)
    return s.build()


def emit_rmsnorm_f32():
    """Real GPU RMSNorm (Helix Milestone H):
    Bindings: 0 = float x[], 1 = float w[], 2 = float out[].
    Push constants: { uint rows; uint cols; float eps; }.
    Dispatch: (rows, 1, 1), local_size = (64, 1, 1).
    """
    s = Spv()
    s.op(s.caps, OpCapability, CapShader)
    ext = s.id(); s.op(s.exts, OpExtInstImport, ext, *encode_str("GLSL.std.450"))
    s.op(s.mem, OpMemoryModel, AddrLogical, MemGLSL450)

    t_void = s.id(); s.op(s.types, OpTypeVoid, t_void)
    t_fn = s.id(); s.op(s.types, OpTypeFunction, t_fn, t_void)
    t_bool = s.id(); s.op(s.types, OpTypeBool, t_bool)
    t_u32 = s.id(); s.op(s.types, OpTypeInt, t_u32, 32, 0)
    t_f32 = s.id(); s.op(s.types, OpTypeFloat, t_f32, 32)
    t_v3u = s.id(); s.op(s.types, OpTypeVector, t_v3u, t_u32, 3)

    c0 = s.uconst(t_u32, 0); c1 = s.uconst(t_u32, 1); c2 = s.uconst(t_u32, 2); c64 = s.uconst(t_u32, 64)
    cf0 = s.fconst(t_f32, 0.0)
    t_sh = s.id(); s.op(s.types, OpTypeArray, t_sh, t_f32, c64)
    t_rf = s.id(); s.op(s.types, OpTypeRuntimeArray, t_rf, t_f32); s.op(s.decos, OpDecorate, t_rf, DecArrayStride, 4)
    t_bf = s.id(); s.op(s.types, OpTypeStruct, t_bf, t_rf); s.op(s.decos, OpDecorate, t_bf, DecBufferBlock); s.op(s.decos, OpMemberDecorate, t_bf, 0, DecOffset, 0)
    t_pc = s.id(); s.op(s.types, OpTypeStruct, t_pc, t_u32, t_u32, t_f32); s.op(s.decos, OpDecorate, t_pc, DecBlock)
    for i in range(3): s.op(s.decos, OpMemberDecorate, t_pc, i, DecOffset, i * 4)

    pt_bf = s.id(); s.op(s.types, OpTypePointer, pt_bf, SCUniform, t_bf)
    pt_f  = s.id(); s.op(s.types, OpTypePointer, pt_f,  SCUniform, t_f32)
    pt_pc = s.id(); s.op(s.types, OpTypePointer, pt_pc, SCPushConstant, t_pc)
    pt_pcu= s.id(); s.op(s.types, OpTypePointer, pt_pcu,SCPushConstant, t_u32)
    pt_pcf= s.id(); s.op(s.types, OpTypePointer, pt_pcf,SCPushConstant, t_f32)
    pt_wg = s.id(); s.op(s.types, OpTypePointer, pt_wg, SCInput, t_v3u)
    pt_li = s.id(); s.op(s.types, OpTypePointer, pt_li, SCInput, t_u32)
    pt_sh = s.id(); s.op(s.types, OpTypePointer, pt_sh, SCWorkgroup, t_sh)
    pt_shf= s.id(); s.op(s.types, OpTypePointer, pt_shf,SCWorkgroup, t_f32)
    pt_sc = s.id(); s.op(s.types, OpTypePointer, pt_sc, SCWorkgroup, t_f32)

    vx = s.id(); s.op(s.types, OpVariable, pt_bf, vx, SCUniform)
    vw = s.id(); s.op(s.types, OpVariable, pt_bf, vw, SCUniform)
    vo = s.id(); s.op(s.types, OpVariable, pt_bf, vo, SCUniform)
    vpc= s.id(); s.op(s.types, OpVariable, pt_pc, vpc, SCPushConstant)
    vwg= s.id(); s.op(s.types, OpVariable, pt_wg, vwg, SCInput)
    vli= s.id(); s.op(s.types, OpVariable, pt_li, vli, SCInput)
    vsh= s.id(); s.op(s.types, OpVariable, pt_sh, vsh, SCWorkgroup)
    vinv= s.id(); s.op(s.types, OpVariable, pt_sc, vinv, SCWorkgroup)

    s.op(s.decos, OpDecorate, vx, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vx, DecBinding, 0); s.op(s.decos, OpDecorate, vx, DecNonWritable)
    s.op(s.decos, OpDecorate, vw, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vw, DecBinding, 1); s.op(s.decos, OpDecorate, vw, DecNonWritable)
    s.op(s.decos, OpDecorate, vo, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vo, DecBinding, 2)
    s.op(s.decos, OpDecorate, vwg, DecBuiltIn, BI_WorkGroupId)
    s.op(s.decos, OpDecorate, vli, DecBuiltIn, BI_LocalInvocationIndex)

    fn = s.id()
    s.op(s.entries, OpEntryPoint, ExecGLCompute, fn, *encode_str("main"), vwg, vli)
    s.op(s.modes, OpExecutionMode, fn, ModeLocalSize, 64, 1, 1)

    le = s.id(); lh1 = s.id(); lb1 = s.id(); lc1 = s.id(); le1 = s.id()
    lr0 = s.id(); lrh = s.id(); lrb = s.id(); lrc = s.id(); lre = s.id()
    lmid = s.id(); lh2 = s.id(); lb2 = s.id(); lc2 = s.id(); lex = s.id()

    s.op(s.funcs, OpFunction, t_void, fn, 0, t_fn); s.op(s.funcs, OpLabel, le)
    wg = s.id(); s.op(s.funcs, OpLoad, t_v3u, wg, vwg)
    row = s.id(); s.op(s.funcs, OpCompositeExtract, t_u32, row, wg, 0)
    tid = s.id(); s.op(s.funcs, OpLoad, t_u32, tid, vli)
    pcols = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pcols, vpc, c1); cols = s.id(); s.op(s.funcs, OpLoad, t_u32, cols, pcols)
    peps = s.id(); s.op(s.funcs, OpAccessChain, pt_pcf, peps, vpc, c2); eps = s.id(); s.op(s.funcs, OpLoad, t_f32, eps, peps)
    base = s.id(); s.op(s.funcs, OpIMul, t_u32, base, row, cols)
    s.op(s.funcs, OpBranch, lh1)

    s.op(s.funcs, OpLabel, lh1)
    i1 = s.id(); a1 = s.id(); i1n = s.id(); a1n = s.id()
    s.op(s.funcs, OpPhi, t_u32, i1, tid, le, i1n, lc1)
    s.op(s.funcs, OpPhi, t_f32, a1, cf0, le, a1n, lc1)
    ok1 = s.id(); s.op(s.funcs, OpULessThan, t_bool, ok1, i1, cols)
    s.op(s.funcs, OpLoopMerge, le1, lc1, 0); s.op(s.funcs, OpBranchConditional, ok1, lb1, le1)
    s.op(s.funcs, OpLabel, lb1)
    xi = s.id(); s.op(s.funcs, OpIAdd, t_u32, xi, base, i1)
    px = s.id(); s.op(s.funcs, OpAccessChain, pt_f, px, vx, c0, xi); xv = s.id(); s.op(s.funcs, OpLoad, t_f32, xv, px)
    sq = s.id(); s.op(s.funcs, OpFMul, t_f32, sq, xv, xv); s.op(s.funcs, OpFAdd, t_f32, a1n, a1, sq)
    s.op(s.funcs, OpBranch, lc1)
    s.op(s.funcs, OpLabel, lc1); s.op(s.funcs, OpIAdd, t_u32, i1n, i1, c64); s.op(s.funcs, OpBranch, lh1)

    s.op(s.funcs, OpLabel, le1)
    psh = s.id(); s.op(s.funcs, OpAccessChain, pt_shf, psh, vsh, tid); s.op(s.funcs, OpStore, psh, a1)
    s.op(s.funcs, OpControlBarrier, s.uconst(t_u32, ScopeWorkgroup), s.uconst(t_u32, ScopeWorkgroup), s.uconst(t_u32, SemWorkgroupAcqRel))
    ist0 = s.id(); s.op(s.funcs, OpULessThan, t_bool, ist0, tid, c1)
    s.op(s.funcs, OpSelectionMerge, lmid, 0); s.op(s.funcs, OpBranchConditional, ist0, lr0, lmid)

    s.op(s.funcs, OpLabel, lr0); s.op(s.funcs, OpBranch, lrh)
    s.op(s.funcs, OpLabel, lrh)
    rp = s.id(); sp = s.id(); rn = s.id(); sn = s.id()
    s.op(s.funcs, OpPhi, t_u32, rp, c0, lr0, rn, lrc); s.op(s.funcs, OpPhi, t_f32, sp, cf0, lr0, sn, lrc)
    rok = s.id(); s.op(s.funcs, OpULessThan, t_bool, rok, rp, c64)
    s.op(s.funcs, OpLoopMerge, lre, lrc, 0); s.op(s.funcs, OpBranchConditional, rok, lrb, lre)
    s.op(s.funcs, OpLabel, lrb)
    psr = s.id(); s.op(s.funcs, OpAccessChain, pt_shf, psr, vsh, rp); svr = s.id(); s.op(s.funcs, OpLoad, t_f32, svr, psr)
    s.op(s.funcs, OpFAdd, t_f32, sn, sp, svr); s.op(s.funcs, OpBranch, lrc)
    s.op(s.funcs, OpLabel, lrc); s.op(s.funcs, OpIAdd, t_u32, rn, rp, c1); s.op(s.funcs, OpBranch, lrh)
    s.op(s.funcs, OpLabel, lre)
    fcols = s.id(); s.op(s.funcs, OpConvertUToF, t_f32, fcols, cols)
    mean = s.id(); s.op(s.funcs, OpFDiv, t_f32, mean, sp, fcols)
    me = s.id(); s.op(s.funcs, OpFAdd, t_f32, me, mean, eps)
    invv = s.id(); s.op(s.funcs, OpExtInst, t_f32, invv, ext, GLSL_InverseSqrt, me)
    s.op(s.funcs, OpStore, vinv, invv); s.op(s.funcs, OpBranch, lmid)

    s.op(s.funcs, OpLabel, lmid)
    s.op(s.funcs, OpControlBarrier, s.uconst(t_u32, ScopeWorkgroup), s.uconst(t_u32, ScopeWorkgroup), s.uconst(t_u32, SemWorkgroupAcqRel))
    inv_r = s.id(); s.op(s.funcs, OpLoad, t_f32, inv_r, vinv)
    s.op(s.funcs, OpBranch, lh2)

    s.op(s.funcs, OpLabel, lh2)
    i2 = s.id(); i2n = s.id()
    s.op(s.funcs, OpPhi, t_u32, i2, tid, lmid, i2n, lc2)
    ok2 = s.id(); s.op(s.funcs, OpULessThan, t_bool, ok2, i2, cols)
    s.op(s.funcs, OpLoopMerge, lex, lc2, 0); s.op(s.funcs, OpBranchConditional, ok2, lb2, lex)
    s.op(s.funcs, OpLabel, lb2)
    xi2 = s.id(); s.op(s.funcs, OpIAdd, t_u32, xi2, base, i2)
    px2 = s.id(); s.op(s.funcs, OpAccessChain, pt_f, px2, vx, c0, xi2); xv2 = s.id(); s.op(s.funcs, OpLoad, t_f32, xv2, px2)
    pw2 = s.id(); s.op(s.funcs, OpAccessChain, pt_f, pw2, vw, c0, i2); wv2 = s.id(); s.op(s.funcs, OpLoad, t_f32, wv2, pw2)
    t1 = s.id(); s.op(s.funcs, OpFMul, t_f32, t1, xv2, inv_r)
    res = s.id(); s.op(s.funcs, OpFMul, t_f32, res, t1, wv2)
    po = s.id(); s.op(s.funcs, OpAccessChain, pt_f, po, vo, c0, xi2); s.op(s.funcs, OpStore, po, res)
    s.op(s.funcs, OpBranch, lc2)
    s.op(s.funcs, OpLabel, lc2); s.op(s.funcs, OpIAdd, t_u32, i2n, i2, c64); s.op(s.funcs, OpBranch, lh2)

    s.op(s.funcs, OpLabel, lex); s.op(s.funcs, OpReturn); s.op(s.funcs, OpFunctionEnd)
    return s.build()


def emit_rope_neox_f32():
    """Real GPU NeoX RoPE (in-place, Helix Milestone H):
    Bindings: 0 = float qk[], 1 = float cos_row[], 2 = float sin_row[].
    Push constants: { uint n_heads; uint head_dim; uint pad; }.
    Dispatch: (n_heads, 1, 1), local_size = (64, 1, 1).
    """
    s = Spv()
    s.op(s.caps, OpCapability, CapShader)
    s.op(s.mem, OpMemoryModel, AddrLogical, MemGLSL450)
    t_void = s.id(); s.op(s.types, OpTypeVoid, t_void)
    t_fn = s.id(); s.op(s.types, OpTypeFunction, t_fn, t_void)
    t_bool = s.id(); s.op(s.types, OpTypeBool, t_bool)
    t_u32 = s.id(); s.op(s.types, OpTypeInt, t_u32, 32, 0)
    t_f32 = s.id(); s.op(s.types, OpTypeFloat, t_f32, 32)
    t_v3u = s.id(); s.op(s.types, OpTypeVector, t_v3u, t_u32, 3)

    c0 = s.uconst(t_u32, 0); c1 = s.uconst(t_u32, 1); c64 = s.uconst(t_u32, 64)
    t_rf = s.id(); s.op(s.types, OpTypeRuntimeArray, t_rf, t_f32); s.op(s.decos, OpDecorate, t_rf, DecArrayStride, 4)
    t_bf = s.id(); s.op(s.types, OpTypeStruct, t_bf, t_rf); s.op(s.decos, OpDecorate, t_bf, DecBufferBlock); s.op(s.decos, OpMemberDecorate, t_bf, 0, DecOffset, 0)
    t_pc = s.id(); s.op(s.types, OpTypeStruct, t_pc, t_u32, t_u32, t_u32); s.op(s.decos, OpDecorate, t_pc, DecBlock)
    for i in range(3): s.op(s.decos, OpMemberDecorate, t_pc, i, DecOffset, i * 4)

    pt_bf = s.id(); s.op(s.types, OpTypePointer, pt_bf, SCUniform, t_bf)
    pt_f  = s.id(); s.op(s.types, OpTypePointer, pt_f,  SCUniform, t_f32)
    pt_pc = s.id(); s.op(s.types, OpTypePointer, pt_pc, SCPushConstant, t_pc)
    pt_pcu= s.id(); s.op(s.types, OpTypePointer, pt_pcu,SCPushConstant, t_u32)
    pt_wg = s.id(); s.op(s.types, OpTypePointer, pt_wg, SCInput, t_v3u)
    pt_li = s.id(); s.op(s.types, OpTypePointer, pt_li, SCInput, t_u32)

    vq = s.id(); s.op(s.types, OpVariable, pt_bf, vq, SCUniform)
    vc = s.id(); s.op(s.types, OpVariable, pt_bf, vc, SCUniform)
    vs = s.id(); s.op(s.types, OpVariable, pt_bf, vs, SCUniform)
    vpc= s.id(); s.op(s.types, OpVariable, pt_pc, vpc, SCPushConstant)
    vwg= s.id(); s.op(s.types, OpVariable, pt_wg, vwg, SCInput)
    vli= s.id(); s.op(s.types, OpVariable, pt_li, vli, SCInput)

    s.op(s.decos, OpDecorate, vq, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vq, DecBinding, 0)
    s.op(s.decos, OpDecorate, vc, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vc, DecBinding, 1); s.op(s.decos, OpDecorate, vc, DecNonWritable)
    s.op(s.decos, OpDecorate, vs, DecDescriptorSet, 0); s.op(s.decos, OpDecorate, vs, DecBinding, 2); s.op(s.decos, OpDecorate, vs, DecNonWritable)
    s.op(s.decos, OpDecorate, vwg, DecBuiltIn, BI_WorkGroupId)
    s.op(s.decos, OpDecorate, vli, DecBuiltIn, BI_LocalInvocationIndex)

    fn = s.id()
    s.op(s.entries, OpEntryPoint, ExecGLCompute, fn, *encode_str("main"), vwg, vli)
    s.op(s.modes, OpExecutionMode, fn, ModeLocalSize, 64, 1, 1)

    le = s.id(); lh = s.id(); lb = s.id(); lc = s.id(); lx = s.id()
    s.op(s.funcs, OpFunction, t_void, fn, 0, t_fn); s.op(s.funcs, OpLabel, le)
    wg = s.id(); s.op(s.funcs, OpLoad, t_v3u, wg, vwg)
    h = s.id(); s.op(s.funcs, OpCompositeExtract, t_u32, h, wg, 0)
    tid = s.id(); s.op(s.funcs, OpLoad, t_u32, tid, vli)
    pd = s.id(); s.op(s.funcs, OpAccessChain, pt_pcu, pd, vpc, c1); dim = s.id(); s.op(s.funcs, OpLoad, t_u32, dim, pd)
    half = s.id(); s.op(s.funcs, OpShiftRightLogical, t_u32, half, dim, c1)
    hb = s.id(); s.op(s.funcs, OpIMul, t_u32, hb, h, dim)
    s.op(s.funcs, OpBranch, lh)

    s.op(s.funcs, OpLabel, lh)
    ip = s.id(); in_ = s.id()
    s.op(s.funcs, OpPhi, t_u32, ip, tid, le, in_, lc)
    ok = s.id(); s.op(s.funcs, OpULessThan, t_bool, ok, ip, half)
    s.op(s.funcs, OpLoopMerge, lx, lc, 0); s.op(s.funcs, OpBranchConditional, ok, lb, lx)

    s.op(s.funcs, OpLabel, lb)
    i0 = s.id(); s.op(s.funcs, OpIAdd, t_u32, i0, hb, ip)
    i1 = s.id(); s.op(s.funcs, OpIAdd, t_u32, i1, i0, half)
    p0 = s.id(); s.op(s.funcs, OpAccessChain, pt_f, p0, vq, c0, i0); x0 = s.id(); s.op(s.funcs, OpLoad, t_f32, x0, p0)
    p1 = s.id(); s.op(s.funcs, OpAccessChain, pt_f, p1, vq, c0, i1); x1 = s.id(); s.op(s.funcs, OpLoad, t_f32, x1, p1)
    pc_ = s.id(); s.op(s.funcs, OpAccessChain, pt_f, pc_, vc, c0, ip); cv = s.id(); s.op(s.funcs, OpLoad, t_f32, cv, pc_)
    ps_ = s.id(); s.op(s.funcs, OpAccessChain, pt_f, ps_, vs, c0, ip); sv = s.id(); s.op(s.funcs, OpLoad, t_f32, sv, ps_)
    x0c = s.id(); s.op(s.funcs, OpFMul, t_f32, x0c, x0, cv)
    x1s = s.id(); s.op(s.funcs, OpFMul, t_f32, x1s, x1, sv)
    y0 = s.id(); s.op(s.funcs, OpFSub, t_f32, y0, x0c, x1s)
    x0s = s.id(); s.op(s.funcs, OpFMul, t_f32, x0s, x0, sv)
    x1c = s.id(); s.op(s.funcs, OpFMul, t_f32, x1c, x1, cv)
    y1 = s.id(); s.op(s.funcs, OpFAdd, t_f32, y1, x0s, x1c)
    s.op(s.funcs, OpStore, p0, y0); s.op(s.funcs, OpStore, p1, y1)
    s.op(s.funcs, OpBranch, lc)

    s.op(s.funcs, OpLabel, lc); s.op(s.funcs, OpIAdd, t_u32, in_, ip, c64); s.op(s.funcs, OpBranch, lh)
    s.op(s.funcs, OpLabel, lx); s.op(s.funcs, OpReturn); s.op(s.funcs, OpFunctionEnd)
    return s.build()


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "src/backend/vulkan/helix_vk_shaders.h"
    shaders = [
        ("helix_spv_gemm_f32", _emit_gemm_f32()),
        ("helix_spv_silu_mul_f32", _emit_silu_mul_f32()),
        ("helix_spv_q4k_matmul", emit_q4k_matmul()),
        ("helix_spv_q6k_matmul", emit_q6k_matmul()),
        ("helix_spv_q8_0_matmul", emit_q8_0_matmul()),
        ("helix_spv_rmsnorm_f32", emit_rmsnorm_f32()),
        ("helix_spv_rope_neox_f32", emit_rope_neox_f32()),
    ]
    with open(out, "w") as f:
        f.write("/* Auto-generated by src/backend/vulkan/gen_spirv.py — SPIR-V 1.3 */\n")
        f.write("#ifndef HELIX_VK_SHADERS_H\n#define HELIX_VK_SHADERS_H\n#include <stdint.h>\n\n")
        for name, words in shaders:
            f.write(f"static const uint32_t {name}[] = {{\n")
            for i in range(0, len(words), 8):
                f.write("    " + ", ".join(f"0x{w:08x}u" for w in words[i:i+8]) + ",\n")
            f.write("};\n\n")
        f.write("#endif /* HELIX_VK_SHADERS_H */\n")
    for name, words in shaders:
        print(f"  {name}: {len(words)} words ({len(words)*4}B)")
