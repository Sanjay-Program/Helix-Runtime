# Graph execution

Source: `src/graph/graph_ir.c`, `include/bdna.h`.

## Model

The graph is a DAG of SSA values and operation nodes.

- `bdna_graph_t` holds fixed-capacity arrays of values and nodes allocated with
  `calloc` (`BDNA_MAX_GRAPH_NODES`, `BDNA_MAX_GRAPH_VALUES`).
- `bdna_graph_value` creates a named value with shape, ndim, and dtype.
- Operation builders (`bdna_graph_add`, `bdna_graph_matmul`,
  `bdna_graph_relu`, `bdna_graph_linear`, attention helpers, etc.) add a node,
  connect input values, and return an output SSA value.
- `bdna_graph_compute` builds an execution order with Kahn topological sort
  and runs nodes whose inputs are ready.
- `bdna_graph_backward` propagates gradients from a loss value using the
  registered node backward functions.
- `bdna_graph_optimize` accepts flag bits:
  `BDNA_OPT_FUSE_OPS`, `BDNA_OPT_DEAD_CODE`, `BDNA_OPT_CONSTANT_FOLD`,
  `BDNA_OPT_MEMORY_PLAN`, `BDNA_OPT_ALL`. The implementation is partial; do
  not assume every pass has full semantic coverage.
- `bdna_model_save` / `bdna_model_load` serialize the graph and its tensors in
  a `.bdna` binary file.

## Execution flow

```mermaid
flowchart TD
    V1["bdna_graph_value(x)"] --> ADDNODE["bdna_graph_add(g, x, y)"]
    V2["bdna_graph_value(y)"] --> ADDNODE
    ADDNODE --> NODE["node added to graph->nodes"]
    NODE --> OUT["output SSA value"]
    OUT --> COMPUTE["bdna_graph_compute(g)"]
    COMPUTE --> SORT["Kahn topological sort"]
    SORT --> ORDER["g->execution_order[]"]
    ORDER --> RUN["execute each node op\nswitch on bdna_op_t"]
    RUN --> TENSOR["g->values[i].tensor"]
    COMPUTE --> BACK["bdna_graph_backward(g, loss)"]
    BACK --> GRAD["per-value gradient tensors"]
```

## Operator enum

`bdna_op_t` covers elementwise arithmetic, matmul/batched matmul, activations,
softmax, normalization, convolution and pooling, reshape/transpose/concat/split/
slice/pad, embedding/linear/dropout, attention variants, RoPE/ALiBi, GQA,
graph-ML scatter/gather/segment-sum, temporal memory, and time encoding.

Declaring an enum value does not prove full or tested execution. The
[implementation inventory](IMPLEMENTATION_INVENTORY.md) records coverage.

## Ownership

- Graph metadata is heap-allocated by `bdna_graph_create` and released by
  `bdna_graph_destroy`.
- Value tensors produced during execution may be allocated in a provided
  arena or the thread workspace. Their lifetime follows that allocator.
- A value obtained before `bdna_graph_compute` has no computed tensor;
  `bdna_graph_get_tensor` returns `NULL`. The public API test checks this.

## Python usage

```python
import bdna

bdna.init_runtime(num_threads=2)
alloc = bdna.BDNAAllocator(1024 * 1024 * 10)
g = bdna.Graph(alloc)
x = g.value(shape=[2, 2], name="x")
w = g.value(shape=[2, 2], name="w")
b = g.value(shape=[2], name="b")
out = g.linear(x, w, b)
g.compute()
print(out.tensor().to_list())
bdna.shutdown_runtime()
```

## Limits and gaps

- Shape inference and validation are basic. Binary ops use the larger extent
  per dimension rather than full broadcasting rules.
- Error checks for invalid graph inputs and graph loader bounds are
  incomplete. Graph files are not treated as trusted input.
- The graph optimizer is partial.
- The verified transformer model path in `src/model/model.c` does not execute
  through this graph IR.

## Tests

- `tests/test_graph.c`
- `tests/test_universal.c`
- `tests/test_public_api.c` (basic graph creation and pre-compute access)
- `tests/test_model.c` (`.bdna` save/load fixture)
