#define _POSIX_C_SOURCE 200809L
#include "../backend.h"
#include "helix_vk_shaders.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double vk_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* --------------------------------------------------------------------------
 * Minimal Khronos Vulkan 1.x C ABI subset (loaded via dlopen("libvulkan.so.1"))
 * Zero compile-time vulkan-headers dependency; CPU-only builds work everywhere.
 * -------------------------------------------------------------------------- */
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t  VkResult;

typedef struct VkInstance_T*       VkInstance;
typedef struct VkPhysicalDevice_T* VkPhysicalDevice;
typedef struct VkDevice_T*         VkDevice;
typedef struct VkQueue_T*          VkQueue;
typedef struct VkCommandPool_T*    VkCommandPool;
typedef struct VkCommandBuffer_T*  VkCommandBuffer;
typedef struct VkBuffer_T*         VkBuffer;
typedef struct VkDeviceMemory_T*   VkDeviceMemory;
typedef struct VkShaderModule_T*   VkShaderModule;
typedef struct VkDescriptorSetLayout_T* VkDescriptorSetLayout;
typedef struct VkPipelineLayout_T* VkPipelineLayout;
typedef struct VkPipeline_T*       VkPipeline;
typedef struct VkDescriptorPool_T* VkDescriptorPool;
typedef struct VkDescriptorSet_T*  VkDescriptorSet;
typedef struct VkFence_T*          VkFence;
typedef struct VkPipelineCache_T*  VkPipelineCache;

#define VK_SUCCESS 0
#define VK_API_VERSION_1_0 ((1u << 22) | (0u << 12) | 0u)
#define VK_STRUCTURE_TYPE_APPLICATION_INFO               0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO           1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO       2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO             3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO                    4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO           5
#define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO              8
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO             12
#define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO      16
#define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
#define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO   29
#define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO    30
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO    33
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO   34
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET           35
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO       39
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO   40
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO      42
#define VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO     17
#define VK_STRUCTURE_TYPE_MEMORY_BARRIER                 46
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT             0x00000800u
#define VK_ACCESS_SHADER_READ_BIT                        0x00000020u
#define VK_ACCESS_SHADER_WRITE_BIT                       0x00000040u
#define VK_ERROR_DEVICE_LOST                             (-4)

#define VK_QUEUE_COMPUTE_BIT              0x00000002u
#define VK_PHYSICAL_DEVICE_TYPE_IGPU      1
#define VK_PHYSICAL_DEVICE_TYPE_DGPU      2
#define VK_PHYSICAL_DEVICE_TYPE_CPU       4
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL   0x00000001u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE   0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT  0x00000004u
#define VK_MEMORY_HEAP_DEVICE_LOCAL       0x00000001u
#define VK_BUFFER_USAGE_STORAGE_BUFFER    0x00000020u
#define VK_SHARING_MODE_EXCLUSIVE         0
#define VK_SHADER_STAGE_COMPUTE_BIT       0x00000020u
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_PIPELINE_BIND_POINT_COMPUTE    1
#define VK_COMMAND_POOL_CREATE_RESET      0x00000002u
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY   0
#define VK_COMMAND_BUFFER_ONE_TIME_SUBMIT 0x00000001u
#define VK_DESCRIPTOR_POOL_FREE_SET       0x00000002u

typedef struct {
    uint32_t sType; const void* pNext;
    const char* pApplicationName; uint32_t applicationVersion;
    const char* pEngineName; uint32_t engineVersion; uint32_t apiVersion;
} VkApplicationInfo;

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t _pad[4096]; /* generous padding for limits + sparseProperties */
} VkPhysicalDeviceProperties;

typedef struct { char extensionName[256]; uint32_t specVersion; } VkExtensionProperties;
typedef struct {
    VkFlags queueFlags; uint32_t queueCount, timestampValidBits;
    uint32_t gx, gy, gz;
} VkQueueFamilyProperties;

typedef struct { VkFlags propertyFlags; uint32_t heapIndex; } VkMemoryType;
typedef struct { VkDeviceSize size; VkFlags flags; } VkMemoryHeap;
typedef struct {
    uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueFamilyIndex, queueCount; const float* pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    VkDeviceSize size; VkFlags usage; uint32_t sharingMode;
    uint32_t queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct { VkDeviceSize size, alignment; uint32_t memoryTypeBits; } VkMemoryRequirements;

typedef struct {
    uint32_t sType; const void* pNext;
    VkDeviceSize allocationSize; uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct { uint32_t sType; const void* pNext; VkFlags srcAccessMask; VkFlags dstAccessMask; } VkMemoryBarrier;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; size_t initialDataSize; const void* pInitialData; } VkPipelineCacheCreateInfo;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex; } VkCommandPoolCreateInfo;
typedef struct { uint32_t sType; const void* pNext; VkCommandPool commandPool; uint32_t level, commandBufferCount; } VkCommandBufferAllocateInfo;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; const void* pInheritanceInfo; } VkCommandBufferBeginInfo;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; } VkFenceCreateInfo;
typedef struct {
    uint32_t sType; const void* pNext;
    uint32_t waitSemaphoreCount; const void* pWaitSemaphores; const void* pWaitDstStageMask;
    uint32_t commandBufferCount; const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount; const void* pSignalSemaphores;
} VkSubmitInfo;

typedef struct { uint32_t sType; const void* pNext; VkFlags flags; size_t codeSize; const uint32_t* pCode; } VkShaderModuleCreateInfo;
typedef struct { uint32_t binding, descriptorType, descriptorCount; VkFlags stageFlags; const void* pImmutableSamplers; } VkDescriptorSetLayoutBinding;
typedef struct { uint32_t sType; const void* pNext; VkFlags flags; uint32_t bindingCount; const VkDescriptorSetLayoutBinding* pBindings; } VkDescriptorSetLayoutCreateInfo;
typedef struct { VkFlags stageFlags; uint32_t offset, size; } VkPushConstantRange;
typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges;
} VkPipelineLayoutCreateInfo;
typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags; uint32_t stage;
    VkShaderModule module; const char* pName; const void* pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;
typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout; VkPipeline basePipelineHandle; int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;
typedef struct { uint32_t type, descriptorCount; } VkDescriptorPoolSize;
typedef struct {
    uint32_t sType; const void* pNext; VkFlags flags; uint32_t maxSets;
    uint32_t poolSizeCount; const VkDescriptorPoolSize* pPoolSizes;
} VkDescriptorPoolCreateInfo;
typedef struct {
    uint32_t sType; const void* pNext; VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount; const VkDescriptorSetLayout* pSetLayouts;
} VkDescriptorSetAllocateInfo;
typedef struct { VkBuffer buffer; VkDeviceSize offset, range; } VkDescriptorBufferInfo;
typedef struct {
    uint32_t sType; const void* pNext; VkDescriptorSet dstSet;
    uint32_t dstBinding, dstArrayElement, descriptorCount, descriptorType;
    const void* pImageInfo; const VkDescriptorBufferInfo* pBufferInfo; const void* pTexelBufferView;
} VkWriteDescriptorSet;

typedef void (*PFN_vkVoid)(void);
typedef PFN_vkVoid (*PFN_vkGetInstanceProcAddr)(VkInstance, const char*);

typedef struct {
    void* lib;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t qfam;
    VkDevice dev;
    VkQueue queue;
    VkCommandPool cpool;
    VkDescriptorPool dpool;
    VkPipelineCache pcache;
    int dev_lost;

    /* Pipelines */
    VkDescriptorSetLayout dsl_gemm;
    VkPipelineLayout pl_gemm;
    VkShaderModule sm_gemm;
    VkPipeline pipe_gemm;

    VkDescriptorSetLayout dsl_silu;
    VkPipelineLayout pl_silu;
    VkShaderModule sm_silu;
    VkPipeline pipe_silu;

    /* Helix 4.5: Quantized GGUF matmul pipelines (shared 3-binding DSL) */
    VkDescriptorSetLayout dsl_q;
    VkPipelineLayout pl_q;
    VkShaderModule sm_q4k, sm_q6k, sm_q8_0, sm_rmsnorm, sm_rope;
    VkPipeline pipe_q4k, pipe_q6k, pipe_q8_0, pipe_rmsnorm, pipe_rope;

    /* Persistent reusable activation/output GPU buffers + mapped pointers */
    VkBuffer x_buf, y_buf;
    VkDeviceMemory x_mem, y_mem;
    void* x_map;
    void* y_map;
    size_t x_cap, y_cap;
    VkDescriptorSet q_ds[HELIX_VK_MAX_BATCH_OPS];
    VkDescriptorSet silu_ds;
    VkDescriptorSet norm_ds;
    VkCommandBuffer q_cb;
    VkFence q_fence;

    /* Queried device extension flags & honest memory split */
    int ext_mem_host;
    int ext_mem_budget;
    int ext_push_desc;
    int ext_timeline_sem;
    uint64_t dedicated_vram_bytes;
    uint64_t shared_heap_bytes;

    /* Telemetry v2 */
    uint64_t persist_bytes;
    uint64_t q_ops;
    uint64_t q_submits;
    uint64_t q_fences;
    uint64_t q_upload_bytes;
    uint64_t q_download_bytes;
    uint64_t q_alloc_count;
    double q_dispatch_ms;
    double q_xfer_ms;

    /* Loaded function pointers */
    VkResult (*create_inst)(const VkInstanceCreateInfo*, const void*, VkInstance*);
    void     (*destroy_inst)(VkInstance, const void*);
    VkResult (*enum_phys)(VkInstance, uint32_t*, VkPhysicalDevice*);
    void     (*get_props)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
    void     (*get_mem_props)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
    void     (*get_qfams)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
    VkResult (*enum_dev_exts)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
    VkResult (*create_dev)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
    void     (*destroy_dev)(VkDevice, const void*);
    void     (*get_queue)(VkDevice, uint32_t, uint32_t, VkQueue*);
    VkResult (*create_buf)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
    void     (*destroy_buf)(VkDevice, VkBuffer, const void*);
    void     (*get_buf_req)(VkDevice, VkBuffer, VkMemoryRequirements*);
    VkResult (*alloc_mem)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
    void     (*free_mem)(VkDevice, VkDeviceMemory, const void*);
    VkResult (*bind_buf)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkResult (*map_mem)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
    void     (*unmap_mem)(VkDevice, VkDeviceMemory);
    VkResult (*create_sm)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
    void     (*destroy_sm)(VkDevice, VkShaderModule, const void*);
    VkResult (*create_dsl)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
    void     (*destroy_dsl)(VkDevice, VkDescriptorSetLayout, const void*);
    VkResult (*create_pl)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
    void     (*destroy_pl)(VkDevice, VkPipelineLayout, const void*);
    VkResult (*create_cp)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
    void     (*destroy_pipe)(VkDevice, VkPipeline, const void*);
    VkResult (*create_pcache)(VkDevice, const VkPipelineCacheCreateInfo*, const void*, VkPipelineCache*);
    void     (*destroy_pcache)(VkDevice, VkPipelineCache, const void*);
    VkResult (*create_dp)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
    void     (*destroy_dp)(VkDevice, VkDescriptorPool, const void*);
    VkResult (*alloc_ds)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
    void     (*update_ds)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
    VkResult (*free_ds)(VkDevice, VkDescriptorPool, uint32_t, const VkDescriptorSet*);
    VkResult (*create_cpool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
    void     (*destroy_cpool)(VkDevice, VkCommandPool, const void*);
    VkResult (*alloc_cb)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
    void     (*free_cb)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*);
    VkResult (*begin_cb)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
    VkResult (*end_cb)(VkCommandBuffer);
    void     (*cmd_bind_pipe)(VkCommandBuffer, uint32_t, VkPipeline);
    void     (*cmd_bind_ds)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
    void     (*cmd_push)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*);
    void     (*cmd_dispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
    void     (*cmd_barrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*);
    VkResult (*create_fence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
    void     (*destroy_fence)(VkDevice, VkFence, const void*);
    VkResult (*reset_fences)(VkDevice, uint32_t, const VkFence*);
    VkResult (*reset_cb)(VkCommandBuffer, VkFlags);
    VkResult (*q_submit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
    VkResult (*wait_fences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
    VkResult (*dev_wait_idle)(VkDevice);
} vk_state_t;

/* Mirror opaque handle structs from backend_registry.c */
struct helix_bk_buf_vk {
    void* ptr;
    size_t bytes;
    int is_vk;
    VkBuffer buf;
    VkDeviceMemory mem;
};
struct helix_bk_ctx_vk {
    helix_bk_id_t id;
    char dev_name[128];
    vk_state_t* vk;
};

static int load_vk_fns(vk_state_t* v, PFN_vkGetInstanceProcAddr gipa) {
#define L0(field, sym) do { v->field = (void*)gipa(NULL, sym); if (!v->field) return 0; } while (0)
    L0(create_inst, "vkCreateInstance");
#undef L0
    return 1;
}

static int load_vk_inst_fns(vk_state_t* v, PFN_vkGetInstanceProcAddr gipa) {
#define LI(field, sym) do { v->field = (void*)gipa(v->inst, sym); if (!v->field) return 0; } while (0)
    LI(destroy_inst,  "vkDestroyInstance");
    LI(enum_phys,     "vkEnumeratePhysicalDevices");
    LI(get_props,     "vkGetPhysicalDeviceProperties");
    LI(get_mem_props, "vkGetPhysicalDeviceMemoryProperties");
    LI(get_qfams,     "vkGetPhysicalDeviceQueueFamilyProperties");
    v->enum_dev_exts = (void*)gipa(v->inst, "vkEnumerateDeviceExtensionProperties");
    LI(create_dev,    "vkCreateDevice");
    LI(destroy_dev,   "vkDestroyDevice");
    LI(get_queue,     "vkGetDeviceQueue");
    LI(create_buf,    "vkCreateBuffer");
    LI(destroy_buf,   "vkDestroyBuffer");
    LI(get_buf_req,   "vkGetBufferMemoryRequirements");
    LI(alloc_mem,     "vkAllocateMemory");
    LI(free_mem,      "vkFreeMemory");
    LI(bind_buf,      "vkBindBufferMemory");
    LI(map_mem,       "vkMapMemory");
    LI(unmap_mem,     "vkUnmapMemory");
    LI(create_sm,     "vkCreateShaderModule");
    LI(destroy_sm,    "vkDestroyShaderModule");
    LI(create_dsl,    "vkCreateDescriptorSetLayout");
    LI(destroy_dsl,   "vkDestroyDescriptorSetLayout");
    LI(create_pl,     "vkCreatePipelineLayout");
    LI(destroy_pl,    "vkDestroyPipelineLayout");
    LI(create_cp,     "vkCreateComputePipelines");
    LI(destroy_pipe,  "vkDestroyPipeline");
    LI(create_pcache, "vkCreatePipelineCache");
    LI(destroy_pcache,"vkDestroyPipelineCache");
    LI(create_dp,     "vkCreateDescriptorPool");
    LI(destroy_dp,    "vkDestroyDescriptorPool");
    LI(alloc_ds,      "vkAllocateDescriptorSets");
    LI(update_ds,     "vkUpdateDescriptorSets");
    LI(free_ds,       "vkFreeDescriptorSets");
    LI(create_cpool,  "vkCreateCommandPool");
    LI(destroy_cpool, "vkDestroyCommandPool");
    LI(alloc_cb,      "vkAllocateCommandBuffers");
    LI(free_cb,       "vkFreeCommandBuffers");
    LI(begin_cb,      "vkBeginCommandBuffer");
    LI(end_cb,        "vkEndCommandBuffer");
    LI(cmd_bind_pipe, "vkCmdBindPipeline");
    LI(cmd_bind_ds,   "vkCmdBindDescriptorSets");
    LI(cmd_push,      "vkCmdPushConstants");
    LI(cmd_dispatch,  "vkCmdDispatch");
    LI(cmd_barrier,   "vkCmdPipelineBarrier");
    LI(create_fence,  "vkCreateFence");
    LI(destroy_fence, "vkDestroyFence");
    LI(reset_fences,  "vkResetFences");
    LI(reset_cb,      "vkResetCommandBuffer");
    LI(q_submit,      "vkQueueSubmit");
    LI(wait_fences,   "vkWaitForFences");
    LI(dev_wait_idle, "vkDeviceWaitIdle");
#undef LI
    return 1;
}

static int find_mem_type(const VkPhysicalDeviceMemoryProperties* mp, uint32_t mask, VkFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((mask & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req)) return (int)i;
    }
    return -1;
}

static int pick_best_device(vk_state_t* v, VkPhysicalDevice* out_pd, uint32_t* out_qfam,
                            VkPhysicalDeviceProperties* out_props, VkPhysicalDeviceMemoryProperties* out_mp) {
    uint32_t n = 0;
    if (v->enum_phys(v->inst, &n, NULL) != VK_SUCCESS || n == 0) return 0;
    if (n > 16) n = 16;
    VkPhysicalDevice pds[16];
    if (v->enum_phys(v->inst, &n, pds) != VK_SUCCESS) return 0;

    int best_score = -1;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties pr;
        memset(&pr, 0, sizeof(pr));
        v->get_props(pds[i], &pr);
        uint32_t qn = 0;
        v->get_qfams(pds[i], &qn, NULL);
        if (qn == 0 || qn > 16) continue;
        VkQueueFamilyProperties qf[16];
        v->get_qfams(pds[i], &qn, qf);
        int qidx = -1;
        for (uint32_t q = 0; q < qn; q++) {
            if (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { qidx = (int)q; break; }
        }
        if (qidx < 0) continue;
        int score = 1;
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DGPU) score = 100;
        else if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_IGPU) score = 50;
        else if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 10;
        if (score > best_score) {
            best_score = score;
            *out_pd = pds[i];
            *out_qfam = (uint32_t)qidx;
            *out_props = pr;
            v->get_mem_props(pds[i], out_mp);
        }
    }
    return best_score >= 0;
}

int helix_vk_bk_probe(helix_bk_info_t* out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    out->id = HELIX_BK_VULKAN;
    out->name = "vulkan";
    out->priority = 150;

    void* lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        snprintf(out->device_name, sizeof(out->device_name), "libvulkan.so.1 not found");
        snprintf(out->reason, sizeof(out->reason), "Vulkan loader unavailable");
        return 0;
    }
    PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
    if (!gipa) { dlclose(lib); return 0; }

    vk_state_t v;
    memset(&v, 0, sizeof(v));
    if (!load_vk_fns(&v, gipa)) { dlclose(lib); return 0; }

    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "helix-runtime", 1, "helix", 1, VK_API_VERSION_1_0 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &ai, 0, NULL, 0, NULL };
    if (v.create_inst(&ici, NULL, &v.inst) != VK_SUCCESS || !load_vk_inst_fns(&v, gipa)) {
        dlclose(lib); return 0;
    }

    VkPhysicalDevice pd = NULL;
    uint32_t qfam = 0;
    VkPhysicalDeviceProperties pr;
    VkPhysicalDeviceMemoryProperties mp;
    memset(&pr, 0, sizeof(pr)); memset(&mp, 0, sizeof(mp));
    int ok = pick_best_device(&v, &pd, &qfam, &pr, &mp);
    v.destroy_inst(v.inst, NULL);
    dlclose(lib);
    if (!ok) {
        snprintf(out->device_name, sizeof(out->device_name), "no Vulkan compute device");
        return 0;
    }

    out->available = 1;
    out->vendor_id = pr.vendorID;
    out->device_id = pr.deviceID;
    if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DGPU) { out->dev_type = HELIX_DEV_DGPU; out->priority = 250; }
    else if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_IGPU) { out->dev_type = HELIX_DEV_IGPU; out->mem_is_shared = 1; out->priority = 120; }
    else out->dev_type = HELIX_DEV_CPU;
    snprintf(out->device_name, sizeof(out->device_name), "%.127s", pr.deviceName);
    snprintf(out->api_version, sizeof(out->api_version), "%u.%u.%u",
             (pr.apiVersion >> 22) & 0x7fu, (pr.apiVersion >> 12) & 0x3ffu, pr.apiVersion & 0xfffu);
    snprintf(out->driver_info, sizeof(out->driver_info), "Vulkan %s (dlopen libvulkan.so.1, vendor 0x%04x)",
             out->api_version, pr.vendorID);
    uint64_t best_heap = 0;
    for (uint32_t h = 0; h < mp.memoryHeapCount; h++) {
        if ((mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL) && mp.memoryHeaps[h].size > best_heap)
            best_heap = mp.memoryHeaps[h].size;
    }
    out->mem_total_bytes = best_heap;
    out->mem_free_bytes = best_heap; /* Vulkan core 1.0 does not expose live free bytes without VK_EXT_memory_budget */
    out->caps = HELIX_BK_CAP_F32_GEMM | HELIX_BK_CAP_F32_SILU | (out->mem_is_shared ? HELIX_BK_CAP_UNIFIED_MEM : 0);
    snprintf(out->reason, sizeof(out->reason), "Vulkan compute ready (SPIR-V F32 GEMM + fused SiLU*mul)");
    return 1;
}

static int make_compute_pipeline(vk_state_t* v, const uint32_t* spv, size_t spv_bytes,
                                 uint32_t n_bindings, uint32_t pc_bytes,
                                 VkDescriptorSetLayout* out_dsl, VkPipelineLayout* out_pl,
                                 VkShaderModule* out_sm, VkPipeline* out_pipe) {
    VkDescriptorSetLayoutBinding binds[4];
    for (uint32_t i = 0; i < n_bindings; i++) {
        binds[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, n_bindings, binds };
    if (v->create_dsl(v->dev, &dsl_ci, NULL, out_dsl) != VK_SUCCESS) return 0;

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes };
    VkPipelineLayoutCreateInfo pl_ci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, out_dsl, 1, &pcr };
    if (v->create_pl(v->dev, &pl_ci, NULL, out_pl) != VK_SUCCESS) return 0;

    VkShaderModuleCreateInfo sm_ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spv_bytes, spv };
    if (v->create_sm(v->dev, &sm_ci, NULL, out_sm) != VK_SUCCESS) return 0;

    VkPipelineShaderStageCreateInfo st = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
        VK_SHADER_STAGE_COMPUTE_BIT, *out_sm, "main", NULL
    };
    VkComputePipelineCreateInfo cp_ci = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, st, *out_pl, NULL, -1
    };
    return v->create_cp(v->dev, v->pcache, 1, &cp_ci, NULL, out_pipe) == VK_SUCCESS;
}

helix_status_t helix_vk_ctx_open(helix_bk_ctx_t** out, char* err, size_t err_cap) {
    if (!out) return HELIX_ERR_INVALID;
    *out = NULL;
    vk_state_t* v = (vk_state_t*)calloc(1, sizeof(*v));
    if (!v) return HELIX_ERR_NOMEM;
    v->lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!v->lib) { free(v); if (err && err_cap) snprintf(err, err_cap, "libvulkan.so.1 unavailable"); return HELIX_ERR_UNSUPPORTED; }
    PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(v->lib, "vkGetInstanceProcAddr");
    if (!gipa || !load_vk_fns(v, gipa)) { dlclose(v->lib); free(v); return HELIX_ERR_UNSUPPORTED; }

    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "helix-runtime", 1, "helix", 1, VK_API_VERSION_1_0 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &ai, 0, NULL, 0, NULL };
    if (v->create_inst(&ici, NULL, &v->inst) != VK_SUCCESS || !load_vk_inst_fns(v, gipa)) {
        dlclose(v->lib); free(v);
        if (err && err_cap) snprintf(err, err_cap, "vkCreateInstance failed");
        return HELIX_ERR_IO;
    }
    if (!pick_best_device(v, &v->phys, &v->qfam, &v->props, &v->mem_props)) {
        v->destroy_inst(v->inst, NULL); dlclose(v->lib); free(v);
        if (err && err_cap) snprintf(err, err_cap, "no Vulkan compute device found");
        return HELIX_ERR_UNSUPPORTED;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, v->qfam, 1, &prio };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, NULL, 0, 1, &qci, 0, NULL, 0, NULL, NULL };
    if (v->create_dev(v->phys, &dci, NULL, &v->dev) != VK_SUCCESS) {
        v->destroy_inst(v->inst, NULL); dlclose(v->lib); free(v);
        if (err && err_cap) snprintf(err, err_cap, "vkCreateDevice failed");
        return HELIX_ERR_IO;
    }
    v->get_queue(v->dev, v->qfam, 0, &v->queue);

    VkPipelineCacheCreateInfo pcc_ci = { VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, NULL, 0, 0, NULL };
    (void)v->create_pcache(v->dev, &pcc_ci, NULL, &v->pcache);
    VkCommandPoolCreateInfo cp_ci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, VK_COMMAND_POOL_CREATE_RESET, v->qfam };
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64 };
    VkDescriptorPoolCreateInfo dp_ci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, VK_DESCRIPTOR_POOL_FREE_SET, 16, 1, &ps };
    if (v->create_cpool(v->dev, &cp_ci, NULL, &v->cpool) != VK_SUCCESS ||
        v->create_dp(v->dev, &dp_ci, NULL, &v->dpool) != VK_SUCCESS ||
        !make_compute_pipeline(v, helix_spv_gemm_f32, sizeof(helix_spv_gemm_f32), 3, 12,
                               &v->dsl_gemm, &v->pl_gemm, &v->sm_gemm, &v->pipe_gemm) ||
        !make_compute_pipeline(v, helix_spv_silu_mul_f32, sizeof(helix_spv_silu_mul_f32), 2, 4,
                               &v->dsl_silu, &v->pl_silu, &v->sm_silu, &v->pipe_silu)) {
        helix_vk_ctx_close((helix_bk_ctx_t*)(&(struct helix_bk_ctx_vk){ HELIX_BK_VULKAN, "", v }));
        if (err && err_cap) snprintf(err, err_cap, "failed creating Vulkan compute pipelines");
        return HELIX_ERR_IO;
    }

    /* Create quantized Q4_K / Q6_K / Q8_0 pipelines sharing one descriptor layout. */
    VkDescriptorSetLayoutBinding qbinds[3] = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    VkDescriptorSetLayoutCreateInfo qdsl_ci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, qbinds };
    VkPushConstantRange qpcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 12 };
    VkPipelineLayoutCreateInfo qpl_ci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &v->dsl_q, 1, &qpcr };
    if (v->create_dsl(v->dev, &qdsl_ci, NULL, &v->dsl_q) == VK_SUCCESS &&
        v->create_pl(v->dev, &qpl_ci, NULL, &v->pl_q) == VK_SUCCESS) {
        const uint32_t* spvs[5] = {
            helix_spv_q4k_matmul, helix_spv_q6k_matmul, helix_spv_q8_0_matmul,
            helix_spv_rmsnorm_f32, helix_spv_rope_neox_f32
        };
        size_t spv_sz[5] = {
            sizeof(helix_spv_q4k_matmul), sizeof(helix_spv_q6k_matmul), sizeof(helix_spv_q8_0_matmul),
            sizeof(helix_spv_rmsnorm_f32), sizeof(helix_spv_rope_neox_f32)
        };
        VkShaderModule* sms[5] = { &v->sm_q4k, &v->sm_q6k, &v->sm_q8_0, &v->sm_rmsnorm, &v->sm_rope };
        VkPipeline* pipes[5] = { &v->pipe_q4k, &v->pipe_q6k, &v->pipe_q8_0, &v->pipe_rmsnorm, &v->pipe_rope };
        for (int k = 0; k < 5; k++) {
            VkShaderModuleCreateInfo sm_ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spv_sz[k], spvs[k] };
            if (v->create_sm(v->dev, &sm_ci, NULL, sms[k]) == VK_SUCCESS) {
                VkPipelineShaderStageCreateInfo st = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, *sms[k], "main", NULL };
                VkComputePipelineCreateInfo cp_c = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, st, v->pl_q, NULL, -1 };
                VkResult cr = v->create_cp(v->dev, v->pcache, 1, &cp_c, NULL, pipes[k]);
                if (cr != VK_SUCCESS) fprintf(stderr, "[vk] create_cp quant[%d] failed: %d\n", k, (int)cr);
            }
        }
        VkDescriptorSetLayout dsls[HELIX_VK_MAX_BATCH_OPS];
        for (int i = 0; i < HELIX_VK_MAX_BATCH_OPS; i++) dsls[i] = v->dsl_q;
        VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, v->dpool, HELIX_VK_MAX_BATCH_OPS, dsls };
        v->alloc_ds(v->dev, &dsai, v->q_ds);
        VkDescriptorSetAllocateInfo sdsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, v->dpool, 1, &v->dsl_silu };
        v->alloc_ds(v->dev, &sdsai, &v->silu_ds);
        VkDescriptorSetAllocateInfo ndsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, v->dpool, 1, &v->dsl_q };
        v->alloc_ds(v->dev, &ndsai, &v->norm_ds);
        VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, v->cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
        v->alloc_cb(v->dev, &cbai, &v->q_cb);
        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0 };
        v->create_fence(v->dev, &fci, NULL, &v->q_fence);
    }

    /* Probe real device extensions and separate dedicated VRAM vs shared iGPU heap. */
    if (v->enum_dev_exts) {
        uint32_t ec = 0;
        if (v->enum_dev_exts(v->phys, NULL, &ec, NULL) == VK_SUCCESS && ec > 0) {
            if (ec > 512) ec = 512;
            VkExtensionProperties* exts = (VkExtensionProperties*)calloc(ec, sizeof(*exts));
            if (exts && v->enum_dev_exts(v->phys, NULL, &ec, exts) == VK_SUCCESS) {
                for (uint32_t i = 0; i < ec; i++) {
                    if (strcmp(exts[i].extensionName, "VK_EXT_external_memory_host") == 0) v->ext_mem_host = 1;
                    else if (strcmp(exts[i].extensionName, "VK_EXT_memory_budget") == 0) v->ext_mem_budget = 1;
                    else if (strcmp(exts[i].extensionName, "VK_KHR_push_descriptor") == 0) v->ext_push_desc = 1;
                    else if (strcmp(exts[i].extensionName, "VK_KHR_timeline_semaphore") == 0) v->ext_timeline_sem = 1;
                }
            }
            free(exts);
        }
    }
    uint64_t best_heap = 0;
    for (uint32_t h = 0; h < v->mem_props.memoryHeapCount; h++) {
        if ((v->mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL) &&
            v->mem_props.memoryHeaps[h].size > best_heap) {
            best_heap = v->mem_props.memoryHeaps[h].size;
        }
    }
    if (v->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DGPU) {
        v->dedicated_vram_bytes = best_heap;
    } else if (v->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_IGPU) {
        v->shared_heap_bytes = best_heap;
    }

    struct helix_bk_ctx_vk* c = (struct helix_bk_ctx_vk*)calloc(1, sizeof(*c));
    if (!c) return HELIX_ERR_NOMEM;
    c->id = HELIX_BK_VULKAN;
    snprintf(c->dev_name, sizeof(c->dev_name), "%.127s", v->props.deviceName);
    c->vk = v;
    *out = (helix_bk_ctx_t*)c;
    return HELIX_OK;
}

void helix_vk_ctx_close(helix_bk_ctx_t* ctx_raw) {
    struct helix_bk_ctx_vk* c = (struct helix_bk_ctx_vk*)ctx_raw;
    if (!c) return;
    vk_state_t* v = c->vk;
    if (v) {
        if (v->dev) {
            v->dev_wait_idle(v->dev);
            if (v->x_map) v->unmap_mem(v->dev, v->x_mem);
            if (v->y_map) v->unmap_mem(v->dev, v->y_mem);
            if (v->x_buf) v->destroy_buf(v->dev, v->x_buf, NULL);
            if (v->y_buf) v->destroy_buf(v->dev, v->y_buf, NULL);
            if (v->x_mem) v->free_mem(v->dev, v->x_mem, NULL);
            if (v->y_mem) v->free_mem(v->dev, v->y_mem, NULL);
            if (v->q_fence) v->destroy_fence(v->dev, v->q_fence, NULL);
            if (v->pipe_rope)    v->destroy_pipe(v->dev, v->pipe_rope, NULL);
            if (v->pipe_rmsnorm) v->destroy_pipe(v->dev, v->pipe_rmsnorm, NULL);
            if (v->pipe_q8_0)    v->destroy_pipe(v->dev, v->pipe_q8_0, NULL);
            if (v->pipe_q6k)     v->destroy_pipe(v->dev, v->pipe_q6k, NULL);
            if (v->pipe_q4k)     v->destroy_pipe(v->dev, v->pipe_q4k, NULL);
            if (v->sm_rope)      v->destroy_sm(v->dev, v->sm_rope, NULL);
            if (v->sm_rmsnorm)   v->destroy_sm(v->dev, v->sm_rmsnorm, NULL);
            if (v->sm_q8_0)      v->destroy_sm(v->dev, v->sm_q8_0, NULL);
            if (v->sm_q6k)    v->destroy_sm(v->dev, v->sm_q6k, NULL);
            if (v->sm_q4k)    v->destroy_sm(v->dev, v->sm_q4k, NULL);
            if (v->pl_q)      v->destroy_pl(v->dev, v->pl_q, NULL);
            if (v->dsl_q)     v->destroy_dsl(v->dev, v->dsl_q, NULL);
            if (v->pipe_silu) v->destroy_pipe(v->dev, v->pipe_silu, NULL);
            if (v->sm_silu)   v->destroy_sm(v->dev, v->sm_silu, NULL);
            if (v->pl_silu)   v->destroy_pl(v->dev, v->pl_silu, NULL);
            if (v->dsl_silu)  v->destroy_dsl(v->dev, v->dsl_silu, NULL);
            if (v->pipe_gemm) v->destroy_pipe(v->dev, v->pipe_gemm, NULL);
            if (v->sm_gemm)   v->destroy_sm(v->dev, v->sm_gemm, NULL);
            if (v->pl_gemm)   v->destroy_pl(v->dev, v->pl_gemm, NULL);
            if (v->dsl_gemm)  v->destroy_dsl(v->dev, v->dsl_gemm, NULL);
            if (v->dpool)     v->destroy_dp(v->dev, v->dpool, NULL);
            if (v->cpool)     v->destroy_cpool(v->dev, v->cpool, NULL);
            if (v->pcache)    v->destroy_pcache(v->dev, v->pcache, NULL);
            v->destroy_dev(v->dev, NULL);
        }
        if (v->inst) v->destroy_inst(v->inst, NULL);
        if (v->lib) dlclose(v->lib);
        free(v);
    }
    if (c->dev_name[0]) free(c);
}

const char* helix_vk_ctx_device_name(const helix_bk_ctx_t* ctx_raw) {
    const struct helix_bk_ctx_vk* c = (const struct helix_bk_ctx_vk*)ctx_raw;
    return c ? c->dev_name : "vulkan";
}

helix_status_t helix_vk_buf_alloc(helix_bk_ctx_t* ctx_raw, size_t bytes, helix_bk_buf_t** out) {
    struct helix_bk_ctx_vk* c = (struct helix_bk_ctx_vk*)ctx_raw;
    vk_state_t* v = c->vk;
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER, VK_SHARING_MODE_EXCLUSIVE, 0, NULL };
    VkBuffer buf = NULL;
    if (v->create_buf(v->dev, &bci, NULL, &buf) != VK_SUCCESS) return HELIX_ERR_NOMEM;
    VkMemoryRequirements req;
    v->get_buf_req(v->dev, buf, &req);
    int mt = find_mem_type(&v->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE | VK_MEMORY_PROPERTY_HOST_COHERENT);
    if (mt < 0) { v->destroy_buf(v->dev, buf, NULL); return HELIX_ERR_NOMEM; }
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, (uint32_t)mt };
    VkDeviceMemory mem = NULL;
    if (v->alloc_mem(v->dev, &mai, NULL, &mem) != VK_SUCCESS) { v->destroy_buf(v->dev, buf, NULL); return HELIX_ERR_NOMEM; }
    if (v->bind_buf(v->dev, buf, mem, 0) != VK_SUCCESS) { v->free_mem(v->dev, mem, NULL); v->destroy_buf(v->dev, buf, NULL); return HELIX_ERR_IO; }
    struct helix_bk_buf_vk* b = (struct helix_bk_buf_vk*)calloc(1, sizeof(*b));
    if (!b) { v->free_mem(v->dev, mem, NULL); v->destroy_buf(v->dev, buf, NULL); return HELIX_ERR_NOMEM; }
    b->bytes = bytes; b->is_vk = 1; b->buf = buf; b->mem = mem;
    *out = (helix_bk_buf_t*)b;
    return HELIX_OK;
}

void helix_vk_buf_free(helix_bk_ctx_t* ctx_raw, helix_bk_buf_t* buf_raw) {
    struct helix_bk_ctx_vk* c = (struct helix_bk_ctx_vk*)ctx_raw;
    struct helix_bk_buf_vk* b = (struct helix_bk_buf_vk*)buf_raw;
    if (!c || !b) return;
    vk_state_t* v = c->vk;
    if (b->buf) v->destroy_buf(v->dev, b->buf, NULL);
    if (b->mem) v->free_mem(v->dev, b->mem, NULL);
    free(b);
}

helix_status_t helix_vk_buf_upload(helix_bk_ctx_t* ctx_raw, helix_bk_buf_t* dst_raw, const void* src, size_t bytes) {
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx_raw)->vk;
    struct helix_bk_buf_vk* b = (struct helix_bk_buf_vk*)dst_raw;
    void* p = NULL;
    if (v->map_mem(v->dev, b->mem, 0, bytes, 0, &p) != VK_SUCCESS || !p) return HELIX_ERR_IO;
    memcpy(p, src, bytes);
    v->unmap_mem(v->dev, b->mem);
    return HELIX_OK;
}

helix_status_t helix_vk_buf_download(helix_bk_ctx_t* ctx_raw, const helix_bk_buf_t* src_raw, void* dst, size_t bytes) {
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx_raw)->vk;
    const struct helix_bk_buf_vk* b = (const struct helix_bk_buf_vk*)src_raw;
    void* p = NULL;
    if (v->map_mem(v->dev, b->mem, 0, bytes, 0, &p) != VK_SUCCESS || !p) return HELIX_ERR_IO;
    memcpy(dst, p, bytes);
    v->unmap_mem(v->dev, b->mem);
    return HELIX_OK;
}

static helix_status_t dispatch_vk(vk_state_t* v, VkPipeline pipe, VkPipelineLayout pl, VkDescriptorSetLayout dsl,
                                  struct helix_bk_buf_vk** bufs, uint32_t n_bufs,
                                  const void* pc, uint32_t pc_bytes,
                                  uint32_t gx, uint32_t gy, uint32_t gz) {
    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, v->dpool, 1, &dsl };
    VkDescriptorSet ds = NULL;
    if (v->alloc_ds(v->dev, &dsai, &ds) != VK_SUCCESS) return HELIX_ERR_NOMEM;

    VkDescriptorBufferInfo bi[4];
    VkWriteDescriptorSet wds[4];
    for (uint32_t i = 0; i < n_bufs; i++) {
        bi[i] = (VkDescriptorBufferInfo){ bufs[i]->buf, 0, bufs[i]->bytes };
        wds[i] = (VkWriteDescriptorSet){
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, i, 0, 1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[i], NULL
        };
    }
    v->update_ds(v->dev, n_bufs, wds, 0, NULL);

    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, v->cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer cb = NULL;
    if (v->alloc_cb(v->dev, &cbai, &cb) != VK_SUCCESS) { v->free_ds(v->dev, v->dpool, 1, &ds); return HELIX_ERR_NOMEM; }

    VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_ONE_TIME_SUBMIT, NULL };
    v->begin_cb(cb, &cbbi);
    v->cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    v->cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    v->cmd_push(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    v->cmd_dispatch(cb, gx, gy, gz);
    v->end_cb(cb);

    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0 };
    VkFence fence = NULL;
    v->create_fence(v->dev, &fci, NULL, &fence);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL };
    VkResult sr = v->q_submit(v->queue, 1, &si, fence);
    if (sr == VK_SUCCESS) sr = v->wait_fences(v->dev, 1, &fence, 1, 30000000000ULL);
    if (fence) v->destroy_fence(v->dev, fence, NULL);
    v->free_cb(v->dev, v->cpool, 1, &cb);
    v->free_ds(v->dev, v->dpool, 1, &ds);
    return sr == VK_SUCCESS ? HELIX_OK : HELIX_ERR_IO;
}

helix_status_t helix_vk_gemm_f32(helix_bk_ctx_t* ctx, const float* A, const float* B, float* C,
                                 uint32_t M, uint32_t N, uint32_t K) {
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    size_t sa = (size_t)M * K * sizeof(float);
    size_t sb = (size_t)K * N * sizeof(float);
    size_t sc = (size_t)M * N * sizeof(float);
    helix_bk_buf_t *ba = NULL, *bb = NULL, *bc = NULL;
    if (helix_vk_buf_alloc(ctx, sa, &ba) != HELIX_OK ||
        helix_vk_buf_alloc(ctx, sb, &bb) != HELIX_OK ||
        helix_vk_buf_alloc(ctx, sc, &bc) != HELIX_OK) {
        helix_vk_buf_free(ctx, ba); helix_vk_buf_free(ctx, bb); helix_vk_buf_free(ctx, bc);
        return HELIX_ERR_NOMEM;
    }
    helix_vk_buf_upload(ctx, ba, A, sa);
    helix_vk_buf_upload(ctx, bb, B, sb);
    uint32_t pc[3] = { M, N, K };
    struct helix_bk_buf_vk* bufs[3] = { (struct helix_bk_buf_vk*)ba, (struct helix_bk_buf_vk*)bb, (struct helix_bk_buf_vk*)bc };
    helix_status_t st = dispatch_vk(v, v->pipe_gemm, v->pl_gemm, v->dsl_gemm, bufs, 3, pc, sizeof(pc),
                                    (N + 7u) / 8u, (M + 7u) / 8u, 1u);
    if (st == HELIX_OK) st = helix_vk_buf_download(ctx, bc, C, sc);
    helix_vk_buf_free(ctx, ba); helix_vk_buf_free(ctx, bb); helix_vk_buf_free(ctx, bc);
    return st;
}

helix_status_t helix_vk_silu_mul_f32(helix_bk_ctx_t* ctx, float* gate, const float* up, uint32_t n) {
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    size_t sz = (size_t)n * sizeof(float);
    helix_bk_buf_t *bg = NULL, *bu = NULL;
    if (helix_vk_buf_alloc(ctx, sz, &bg) != HELIX_OK ||
        helix_vk_buf_alloc(ctx, sz, &bu) != HELIX_OK) {
        helix_vk_buf_free(ctx, bg); helix_vk_buf_free(ctx, bu);
        return HELIX_ERR_NOMEM;
    }
    helix_vk_buf_upload(ctx, bg, gate, sz);
    helix_vk_buf_upload(ctx, bu, up, sz);
    uint32_t pc[1] = { n };
    struct helix_bk_buf_vk* bufs[2] = { (struct helix_bk_buf_vk*)bg, (struct helix_bk_buf_vk*)bu };
    helix_status_t st = dispatch_vk(v, v->pipe_silu, v->pl_silu, v->dsl_silu, bufs, 2, pc, sizeof(pc),
                                    (n + 63u) / 64u, 1u, 1u);
    if (st == HELIX_OK) st = helix_vk_buf_download(ctx, bg, gate, sz);
    helix_vk_buf_free(ctx, bg); helix_vk_buf_free(ctx, bu);
    return st;
}

/* --------------------------------------------------------------------------
 * Helix 4.5: Quantized Persistent GPU Weight Engine (Q4_K / Q6_K / Q8_0)
 * -------------------------------------------------------------------------- */
static VkPipeline qpipe_for_type(const vk_state_t* v, uint32_t ggml_type) {
    if (ggml_type == 12u) return v->pipe_q4k;  /* BDNA_GGML_TYPE_Q4_K */
    if (ggml_type == 14u) return v->pipe_q6k;  /* BDNA_GGML_TYPE_Q6_K */
    if (ggml_type == 8u)  return v->pipe_q8_0; /* BDNA_GGML_TYPE_Q8_0 */
    return NULL;
}

int helix_vk_quant_supported(uint32_t ggml_type) {
    return ggml_type == 12u || ggml_type == 14u || ggml_type == 8u;
}

int helix_vk_device_count(void) {
    void* lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return 0;
    PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
    if (!gipa) { dlclose(lib); return 0; }
    vk_state_t v;
    memset(&v, 0, sizeof(v));
    if (!load_vk_fns(&v, gipa)) { dlclose(lib); return 0; }
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "helix-runtime", 1, "helix", 1, VK_API_VERSION_1_0 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &ai, 0, NULL, 0, NULL };
    if (v.create_inst(&ici, NULL, &v.inst) != VK_SUCCESS || !load_vk_inst_fns(&v, gipa)) {
        dlclose(lib); return 0;
    }
    uint32_t n = 0;
    int compute_devs = 0;
    if (v.enum_phys(v.inst, &n, NULL) == VK_SUCCESS && n > 0) {
        if (n > 16) n = 16;
        VkPhysicalDevice pds[16];
        if (v.enum_phys(v.inst, &n, pds) == VK_SUCCESS) {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t qn = 0;
                v.get_qfams(pds[i], &qn, NULL);
                if (qn == 0 || qn > 16) continue;
                VkQueueFamilyProperties qf[16];
                v.get_qfams(pds[i], &qn, qf);
                for (uint32_t q = 0; q < qn; q++) {
                    if (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { compute_devs++; break; }
                }
            }
        }
    }
    v.destroy_inst(v.inst, NULL);
    dlclose(lib);
    return compute_devs;
}

int helix_vk_ctx_device_lost(const helix_bk_ctx_t* ctx) {
    if (!ctx) return 0;
    const vk_state_t* v = ((const struct helix_bk_ctx_vk*)ctx)->vk;
    return v ? v->dev_lost : 0;
}

void helix_vk_inject_device_lost(helix_bk_ctx_t* ctx) {
    if (!ctx) return;
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    if (v) v->dev_lost = 1;
}

helix_status_t helix_vk_alloc_scratch(helix_bk_ctx_t* ctx, size_t max_x_bytes, size_t max_y_bytes) {
    if (!ctx) return HELIX_ERR_INVALID;
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v) return HELIX_ERR_INVALID;
    if (max_x_bytes < 4096) max_x_bytes = 4096;
    if (max_y_bytes < 4096) max_y_bytes = 4096;
    if (max_x_bytes > v->x_cap) {
        if (v->x_map) { v->unmap_mem(v->dev, v->x_mem); v->x_map = NULL; }
        if (v->x_buf) { v->destroy_buf(v->dev, v->x_buf, NULL); v->x_buf = NULL; }
        if (v->x_mem) { v->free_mem(v->dev, v->x_mem, NULL); v->x_mem = NULL; }
        VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, max_x_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER, VK_SHARING_MODE_EXCLUSIVE, 0, NULL };
        if (v->create_buf(v->dev, &bci, NULL, &v->x_buf) != VK_SUCCESS) return HELIX_ERR_NOMEM;
        VkMemoryRequirements req; v->get_buf_req(v->dev, v->x_buf, &req);
        int mt = find_mem_type(&v->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE | VK_MEMORY_PROPERTY_HOST_COHERENT);
        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, (uint32_t)mt };
        if (mt < 0 || v->alloc_mem(v->dev, &mai, NULL, &v->x_mem) != VK_SUCCESS ||
            v->bind_buf(v->dev, v->x_buf, v->x_mem, 0) != VK_SUCCESS ||
            v->map_mem(v->dev, v->x_mem, 0, max_x_bytes, 0, &v->x_map) != VK_SUCCESS) {
            return HELIX_ERR_NOMEM;
        }
        v->x_cap = max_x_bytes;
    }
    if (max_y_bytes > v->y_cap) {
        if (v->y_map) { v->unmap_mem(v->dev, v->y_mem); v->y_map = NULL; }
        if (v->y_buf) { v->destroy_buf(v->dev, v->y_buf, NULL); v->y_buf = NULL; }
        if (v->y_mem) { v->free_mem(v->dev, v->y_mem, NULL); v->y_mem = NULL; }
        VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, max_y_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER, VK_SHARING_MODE_EXCLUSIVE, 0, NULL };
        if (v->create_buf(v->dev, &bci, NULL, &v->y_buf) != VK_SUCCESS) return HELIX_ERR_NOMEM;
        VkMemoryRequirements req; v->get_buf_req(v->dev, v->y_buf, &req);
        int mt = find_mem_type(&v->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE | VK_MEMORY_PROPERTY_HOST_COHERENT);
        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, (uint32_t)mt };
        if (mt < 0 || v->alloc_mem(v->dev, &mai, NULL, &v->y_mem) != VK_SUCCESS ||
            v->bind_buf(v->dev, v->y_buf, v->y_mem, 0) != VK_SUCCESS ||
            v->map_mem(v->dev, v->y_mem, 0, max_y_bytes, 0, &v->y_map) != VK_SUCCESS) {
            return HELIX_ERR_NOMEM;
        }
        v->y_cap = max_y_bytes;
    }
    return HELIX_OK;
}

helix_status_t helix_vk_upload_persist(helix_bk_ctx_t* ctx, const void* src, size_t bytes,
                                     helix_bk_buf_t** out) {
    if (!ctx || !src || bytes == 0 || !out) return HELIX_ERR_INVALID;
    /* Pad to 4-byte multiple for uint32 word indexing in SPIR-V shaders. */
    size_t padded = (bytes + 3u) & ~3u;
    helix_status_t st = helix_vk_buf_alloc(ctx, padded, out);
    if (st != HELIX_OK) return st;
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    struct helix_bk_buf_vk* b = (struct helix_bk_buf_vk*)(*out);
    void* p = NULL;
    if (v->map_mem(v->dev, b->mem, 0, padded, 0, &p) != VK_SUCCESS || !p) {
        helix_vk_buf_free(ctx, *out); *out = NULL; return HELIX_ERR_IO;
    }
    memcpy(p, src, bytes);
    if (padded > bytes) memset((uint8_t*)p + bytes, 0, padded - bytes);
    v->unmap_mem(v->dev, b->mem);
    v->persist_bytes += padded;
    v->q_alloc_count++;
    v->q_upload_bytes += bytes;
    return HELIX_OK;
}

helix_status_t helix_vk_qmatmul_batch_same_x(helix_bk_ctx_t* ctx,
                                             const float* x, size_t x_bytes,
                                             const helix_vk_qop_t* ops, uint32_t n_ops) {
    if (!ctx || !x || x_bytes == 0 || !ops || n_ops == 0 || n_ops > HELIX_VK_MAX_BATCH_OPS) {
        return HELIX_ERR_INVALID;
    }
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v || v->dev_lost || !v->q_cb || !v->q_fence) return HELIX_ERR_IO;

    /* Compute non-overlapping output slices inside persistent y_buf. */
    size_t y_off[HELIX_VK_MAX_BATCH_OPS];
    size_t y_sz[HELIX_VK_MAX_BATCH_OPS];
    VkPipeline pipes[HELIX_VK_MAX_BATCH_OPS];
    size_t total_y = 0;
    for (uint32_t i = 0; i < n_ops; i++) {
        if (!ops[i].w_buf || !ops[i].y || ops[i].rows == 0 || ops[i].cols == 0 || ops[i].n_tok == 0) {
            return HELIX_ERR_INVALID;
        }
        pipes[i] = qpipe_for_type(v, ops[i].ggml_type);
        if (!pipes[i] || !v->q_ds[i]) return HELIX_ERR_UNSUPPORTED;
        size_t sz = (size_t)ops[i].n_tok * ops[i].rows * sizeof(float);
        /* Align slice start to 256 bytes (satisfies minStorageBufferOffsetAlignment on all GPUs). */
        size_t aligned_off = (total_y + 255u) & ~(size_t)255u;
        y_off[i] = aligned_off;
        y_sz[i] = sz;
        total_y = aligned_off + sz;
    }
    if (x_bytes > v->x_cap || total_y > v->y_cap) {
        size_t new_x = x_bytes > v->x_cap ? x_bytes : v->x_cap;
        size_t new_y = total_y > v->y_cap ? total_y : v->y_cap;
        helix_status_t ast = helix_vk_alloc_scratch(ctx, new_x, new_y);
        if (ast != HELIX_OK) return ast;
        v->q_alloc_count++;
    }

    double t0 = vk_now_ms();
    memcpy(v->x_map, x, x_bytes);
    double t1 = vk_now_ms();

    VkDescriptorBufferInfo bi[HELIX_VK_MAX_BATCH_OPS * 3];
    VkWriteDescriptorSet wds[HELIX_VK_MAX_BATCH_OPS * 3];
    for (uint32_t i = 0; i < n_ops; i++) {
        struct helix_bk_buf_vk* wb = (struct helix_bk_buf_vk*)ops[i].w_buf;
        bi[i * 3 + 0] = (VkDescriptorBufferInfo){ wb->buf, 0, wb->bytes };
        bi[i * 3 + 1] = (VkDescriptorBufferInfo){ v->x_buf, 0, x_bytes };
        bi[i * 3 + 2] = (VkDescriptorBufferInfo){ v->y_buf, y_off[i], y_sz[i] };
        for (uint32_t b = 0; b < 3; b++) {
            wds[i * 3 + b] = (VkWriteDescriptorSet){
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[i], b, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[i * 3 + b], NULL
            };
        }
    }
    v->update_ds(v->dev, n_ops * 3u, wds, 0, NULL);

    /* Record ALL independent ops into ONE command buffer, ONE submit, ONE fence wait! */
    v->reset_fences(v->dev, 1, &v->q_fence);
    v->reset_cb(v->q_cb, 0);
    VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_ONE_TIME_SUBMIT, NULL };
    v->begin_cb(v->q_cb, &cbbi);
    for (uint32_t i = 0; i < n_ops; i++) {
        uint32_t pc[3] = { ops[i].rows, ops[i].cols, ops[i].n_tok };
        uint32_t gx = (ops[i].ggml_type == 12u || ops[i].ggml_type == 14u)
                          ? ops[i].rows
                          : ((ops[i].rows + 63u) / 64u);
        v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[i]);
        v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->q_ds[i], 0, NULL);
        v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        v->cmd_dispatch(v->q_cb, gx, ops[i].n_tok, 1u);
    }
    v->end_cb(v->q_cb);

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &v->q_cb, 0, NULL };
    VkResult sr = v->q_submit(v->queue, 1, &si, v->q_fence);
    VkResult wr = (sr == VK_SUCCESS) ? v->wait_fences(v->dev, 1, &v->q_fence, 1, 30000000000ULL) : sr;
    double t2 = vk_now_ms();
    if (sr != VK_SUCCESS || wr != VK_SUCCESS) {
        if (sr == VK_ERROR_DEVICE_LOST || wr == VK_ERROR_DEVICE_LOST) v->dev_lost = 1;
        fprintf(stderr, "[vk] batch submit=%d wait=%d%s\n", (int)sr, (int)wr,
                v->dev_lost ? " (DEVICE LOST -> fallback)" : "");
        return HELIX_ERR_IO;
    }

    size_t dl = 0;
    for (uint32_t i = 0; i < n_ops; i++) {
        memcpy(ops[i].y, (const uint8_t*)v->y_map + y_off[i], y_sz[i]);
        dl += y_sz[i];
    }
    double t3 = vk_now_ms();

    v->q_ops += n_ops;
    v->q_submits += 1;
    v->q_fences += 1;
    v->q_upload_bytes += x_bytes;
    v->q_download_bytes += dl;
    v->q_xfer_ms += (t1 - t0) + (t3 - t2);
    v->q_dispatch_ms += (t2 - t1);
    return HELIX_OK;
}

helix_status_t helix_vk_qmatmul_persist(helix_bk_ctx_t* ctx, uint32_t ggml_type,
                                        helix_bk_buf_t* w_buf,
                                        const float* x, float* y,
                                        uint32_t rows, uint32_t cols, uint32_t n_tok) {
    helix_vk_qop_t op = { ggml_type, w_buf, y, rows, cols, n_tok };
    return helix_vk_qmatmul_batch_same_x(ctx, x, (size_t)n_tok * cols * sizeof(float), &op, 1u);
}

helix_status_t helix_vk_qmatmul(helix_bk_ctx_t* ctx, uint32_t ggml_type,
                                const void* w_raw, size_t w_bytes,
                                const float* x, float* y,
                                uint32_t rows, uint32_t cols, uint32_t n_tok) {
    helix_bk_buf_t* wb = NULL;
    helix_status_t st = helix_vk_upload_persist(ctx, w_raw, w_bytes, &wb);
    if (st != HELIX_OK) return st;
    st = helix_vk_qmatmul_persist(ctx, ggml_type, wb, x, y, rows, cols, n_tok);
    helix_vk_buf_free(ctx, wb);
    return st;
}

void helix_vk_perf_reset(helix_bk_ctx_t* ctx) {
    if (!ctx) return;
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v) return;
    v->q_ops = 0; v->q_submits = 0; v->q_fences = 0;
    v->q_upload_bytes = 0; v->q_download_bytes = 0;
    v->q_dispatch_ms = 0.0; v->q_xfer_ms = 0.0;
}

void helix_vk_perf_stats(const helix_bk_ctx_t* ctx, uint64_t* out_ops,
                         double* out_dispatch_ms, double* out_xfer_ms,
                         uint64_t* out_persist_bytes) {
    if (!ctx) return;
    const vk_state_t* v = ((const struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v) return;
    if (out_ops) *out_ops = v->q_ops;
    if (out_dispatch_ms) *out_dispatch_ms = v->q_dispatch_ms;
    if (out_xfer_ms) *out_xfer_ms = v->q_xfer_ms;
    if (out_persist_bytes) *out_persist_bytes = v->persist_bytes;
}

void helix_vk_perf_stats_v2(const helix_bk_ctx_t* ctx, helix_vk_perf_v2_t* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ctx) return;
    const vk_state_t* v = ((const struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v) return;
    out->ops = v->q_ops;
    out->submits = v->q_submits;
    out->fences = v->q_fences;
    out->upload_bytes = v->q_upload_bytes;
    out->download_bytes = v->q_download_bytes;
    out->alloc_count = v->q_alloc_count;
    out->persist_bytes = v->persist_bytes;
    out->dispatch_ms = v->q_dispatch_ms;
    out->xfer_ms = v->q_xfer_ms;
    out->dedicated_vram_bytes = v->dedicated_vram_bytes;
    out->shared_heap_bytes = v->shared_heap_bytes;
    out->ext_mem_host = v->ext_mem_host;
    out->ext_mem_budget = v->ext_mem_budget;
    out->ext_push_desc = v->ext_push_desc;
    out->ext_timeline_sem = v->ext_timeline_sem;
    out->dev_lost = v->dev_lost;
}

helix_status_t helix_vk_rmsnorm_f32(helix_bk_ctx_t* ctx,
                                    const float* x, const float* w, float* out,
                                    uint32_t rows, uint32_t cols, float eps) {
    if (!ctx || !x || !w || !out || rows == 0 || cols == 0) return HELIX_ERR_INVALID;
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v || v->dev_lost || !v->pipe_rmsnorm) return HELIX_ERR_UNSUPPORTED;
    size_t sx = (size_t)rows * cols * sizeof(float);
    size_t sw = (size_t)cols * sizeof(float);
    helix_bk_buf_t *bx = NULL, *bw = NULL, *bo = NULL;
    if (helix_vk_buf_alloc(ctx, sx, &bx) != HELIX_OK ||
        helix_vk_buf_alloc(ctx, sw, &bw) != HELIX_OK ||
        helix_vk_buf_alloc(ctx, sx, &bo) != HELIX_OK) {
        helix_vk_buf_free(ctx, bx); helix_vk_buf_free(ctx, bw); helix_vk_buf_free(ctx, bo);
        return HELIX_ERR_NOMEM;
    }
    helix_vk_buf_upload(ctx, bx, x, sx);
    helix_vk_buf_upload(ctx, bw, w, sw);
    uint32_t pc[3]; pc[0] = rows; pc[1] = cols; memcpy(&pc[2], &eps, 4);
    struct helix_bk_buf_vk* bufs[3] = { (struct helix_bk_buf_vk*)bx, (struct helix_bk_buf_vk*)bw, (struct helix_bk_buf_vk*)bo };
    helix_status_t st = dispatch_vk(v, v->pipe_rmsnorm, v->pl_q, v->dsl_q, bufs, 3, pc, sizeof(pc), rows, 1u, 1u);
    if (st == HELIX_OK) st = helix_vk_buf_download(ctx, bo, out, sx);
    helix_vk_buf_free(ctx, bx); helix_vk_buf_free(ctx, bw); helix_vk_buf_free(ctx, bo);
    return st;
}

helix_status_t helix_vk_rope_neox_f32(helix_bk_ctx_t* ctx,
                                      float* qk, const float* cos_row, const float* sin_row,
                                      uint32_t n_heads, uint32_t head_dim) {
    if (!ctx || !qk || !cos_row || !sin_row || n_heads == 0 || head_dim == 0 || (head_dim & 1u))
        return HELIX_ERR_INVALID;
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v || v->dev_lost || !v->pipe_rope) return HELIX_ERR_UNSUPPORTED;
    size_t sqk = (size_t)n_heads * head_dim * sizeof(float);
    size_t scs = (size_t)(head_dim / 2u) * sizeof(float);
    helix_bk_buf_t *bq = NULL, *bc = NULL, *bs = NULL;
    if (helix_vk_buf_alloc(ctx, sqk, &bq) != HELIX_OK ||
        helix_vk_buf_alloc(ctx, scs, &bc) != HELIX_OK ||
        helix_vk_buf_alloc(ctx, scs, &bs) != HELIX_OK) {
        helix_vk_buf_free(ctx, bq); helix_vk_buf_free(ctx, bc); helix_vk_buf_free(ctx, bs);
        return HELIX_ERR_NOMEM;
    }
    helix_vk_buf_upload(ctx, bq, qk, sqk);
    helix_vk_buf_upload(ctx, bc, cos_row, scs);
    helix_vk_buf_upload(ctx, bs, sin_row, scs);
    uint32_t pc[3] = { n_heads, head_dim, 0 };
    struct helix_bk_buf_vk* bufs[3] = { (struct helix_bk_buf_vk*)bq, (struct helix_bk_buf_vk*)bc, (struct helix_bk_buf_vk*)bs };
    helix_status_t st = dispatch_vk(v, v->pipe_rope, v->pl_q, v->dsl_q, bufs, 3, pc, sizeof(pc), n_heads, 1u, 1u);
    if (st == HELIX_OK) st = helix_vk_buf_download(ctx, bq, qk, sqk);
    helix_vk_buf_free(ctx, bq); helix_vk_buf_free(ctx, bc); helix_vk_buf_free(ctx, bs);
    return st;
}

helix_status_t helix_vk_ffn_swiglu_chain(helix_bk_ctx_t* ctx,
                                         const float* x, uint32_t hidden, uint32_t inter, uint32_t n_tok,
                                         uint32_t gate_type, helix_bk_buf_t* w_gate,
                                         uint32_t up_type,   helix_bk_buf_t* w_up,
                                         uint32_t down_type, helix_bk_buf_t* w_down,
                                         float* out) {
    if (!ctx || !x || !out || !w_gate || !w_up || !w_down || !hidden || !inter || !n_tok)
        return HELIX_ERR_INVALID;
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v || v->dev_lost || !v->q_cb || !v->q_fence || !v->pipe_silu || !v->silu_ds || !v->cmd_barrier)
        return HELIX_ERR_IO;
    VkPipeline pg = qpipe_for_type(v, gate_type);
    VkPipeline pu = qpipe_for_type(v, up_type);
    VkPipeline pd = qpipe_for_type(v, down_type);
    if (!pg || !pu || !pd) return HELIX_ERR_UNSUPPORTED;

    size_t x_bytes = (size_t)n_tok * hidden * sizeof(float);
    size_t h_bytes = (size_t)n_tok * inter * sizeof(float);
    size_t gate_off = 0;
    size_t up_off   = (gate_off + h_bytes + 255u) & ~(size_t)255u;
    size_t down_off = (up_off + h_bytes + 255u) & ~(size_t)255u;
    size_t total_y  = down_off + x_bytes;
    if (x_bytes > v->x_cap || total_y > v->y_cap) {
        size_t nx = x_bytes > v->x_cap ? x_bytes : v->x_cap;
        size_t ny = total_y > v->y_cap ? total_y : v->y_cap;
        helix_status_t ast = helix_vk_alloc_scratch(ctx, nx, ny);
        if (ast != HELIX_OK) return ast;
        v->q_alloc_count++;
    }

    double t0 = vk_now_ms();
    memcpy(v->x_map, x, x_bytes);
    double t1 = vk_now_ms();

    struct helix_bk_buf_vk* wg = (struct helix_bk_buf_vk*)w_gate;
    struct helix_bk_buf_vk* wu = (struct helix_bk_buf_vk*)w_up;
    struct helix_bk_buf_vk* wd = (struct helix_bk_buf_vk*)w_down;
    VkDescriptorBufferInfo bi[11] = {
        { wg->buf, 0, wg->bytes }, { v->x_buf, 0, x_bytes }, { v->y_buf, gate_off, h_bytes },
        { wu->buf, 0, wu->bytes }, { v->x_buf, 0, x_bytes }, { v->y_buf, up_off,   h_bytes },
        { wd->buf, 0, wd->bytes }, { v->y_buf, gate_off, h_bytes }, { v->y_buf, down_off, x_bytes },
        { v->y_buf, gate_off, h_bytes }, { v->y_buf, up_off, h_bytes },
    };
    VkWriteDescriptorSet wds[11] = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[0], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[1], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[0], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[2], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[3], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[4], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[1], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[5], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[2], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[6], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[2], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[7], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[2], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[8], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->silu_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[9], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->silu_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[10], NULL },
    };
    v->update_ds(v->dev, 11, wds, 0, NULL);

    uint32_t pc_gu[3] = { inter, hidden, n_tok };
    uint32_t pc_dn[3] = { hidden, inter, n_tok };
    uint32_t pc_si[1] = { n_tok * inter };
    uint32_t gx_g = (gate_type == 12u || gate_type == 14u) ? inter : ((inter + 63u) / 64u);
    uint32_t gx_u = (up_type == 12u || up_type == 14u) ? inter : ((inter + 63u) / 64u);
    uint32_t gx_d = (down_type == 12u || down_type == 14u) ? hidden : ((hidden + 63u) / 64u);
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    };

    v->reset_fences(v->dev, 1, &v->q_fence);
    v->reset_cb(v->q_cb, 0);
    VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_ONE_TIME_SUBMIT, NULL };
    v->begin_cb(v->q_cb, &cbbi);

    /* 1. Gate + Up projections (parallel, same input x) */
    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pg);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->q_ds[0], 0, NULL);
    v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_gu), pc_gu);
    v->cmd_dispatch(v->q_cb, gx_g, n_tok, 1u);

    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pu);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->q_ds[1], 0, NULL);
    v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_gu), pc_gu);
    v->cmd_dispatch(v->q_cb, gx_u, n_tok, 1u);

    v->cmd_barrier(v->q_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);

    /* 2. Fused in-place SiLU(gate) * up on GPU */
    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pipe_silu);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_silu, 0, 1, &v->silu_ds, 0, NULL);
    v->cmd_push(v->q_cb, v->pl_silu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_si), pc_si);
    v->cmd_dispatch(v->q_cb, (pc_si[0] + 63u) / 64u, 1u, 1u);

    v->cmd_barrier(v->q_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);

    /* 3. Down projection reading GPU-resident activated hidden vector */
    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pd);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->q_ds[2], 0, NULL);
    v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_dn), pc_dn);
    v->cmd_dispatch(v->q_cb, gx_d, n_tok, 1u);

    v->end_cb(v->q_cb);

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &v->q_cb, 0, NULL };
    VkResult sr = v->q_submit(v->queue, 1, &si, v->q_fence);
    VkResult wr = (sr == VK_SUCCESS) ? v->wait_fences(v->dev, 1, &v->q_fence, 1, 30000000000ULL) : sr;
    double t2 = vk_now_ms();
    if (sr != VK_SUCCESS || wr != VK_SUCCESS) {
        if (sr == VK_ERROR_DEVICE_LOST || wr == VK_ERROR_DEVICE_LOST) v->dev_lost = 1;
        return HELIX_ERR_IO;
    }

    memcpy(out, (const uint8_t*)v->y_map + down_off, x_bytes);
    double t3 = vk_now_ms();

    v->q_ops += 4; /* gate + up + silu_mul + down */
    v->q_submits += 1;
    v->q_fences += 1;
    v->q_upload_bytes += x_bytes;
    v->q_download_bytes += x_bytes;
    v->q_xfer_ms += (t1 - t0) + (t3 - t2);
    v->q_dispatch_ms += (t2 - t1);
    return HELIX_OK;
}

helix_status_t helix_vk_rmsnorm_qkv_chain(helix_bk_ctx_t* ctx,
                                          const float* x, helix_bk_buf_t* w_norm, float eps,
                                          uint32_t hidden, uint32_t n_tok,
                                          const helix_vk_qop_t* qkv_ops, uint32_t n_ops) {
    if (!ctx || !x || !w_norm || !qkv_ops || n_ops == 0 || n_ops > HELIX_VK_MAX_BATCH_OPS || !hidden || !n_tok)
        return HELIX_ERR_INVALID;
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v || v->dev_lost || !v->pipe_rmsnorm || !v->norm_ds || !v->q_cb || !v->q_fence || !v->cmd_barrier)
        return HELIX_ERR_IO;

    size_t x_bytes = (size_t)n_tok * hidden * sizeof(float);
    size_t norm_off = 0;
    size_t cur_off = (norm_off + x_bytes + 255u) & ~(size_t)255u;
    size_t y_off[HELIX_VK_MAX_BATCH_OPS], y_sz[HELIX_VK_MAX_BATCH_OPS];
    VkPipeline pipes[HELIX_VK_MAX_BATCH_OPS];
    for (uint32_t i = 0; i < n_ops; i++) {
        pipes[i] = qpipe_for_type(v, qkv_ops[i].ggml_type);
        if (!pipes[i] || !qkv_ops[i].w_buf || !qkv_ops[i].y) return HELIX_ERR_UNSUPPORTED;
        size_t sz = (size_t)qkv_ops[i].n_tok * qkv_ops[i].rows * sizeof(float);
        y_off[i] = cur_off; y_sz[i] = sz;
        cur_off = (cur_off + sz + 255u) & ~(size_t)255u;
    }
    if (x_bytes > v->x_cap || cur_off > v->y_cap) {
        size_t nx = x_bytes > v->x_cap ? x_bytes : v->x_cap;
        size_t ny = cur_off > v->y_cap ? cur_off : v->y_cap;
        helix_status_t ast = helix_vk_alloc_scratch(ctx, nx, ny);
        if (ast != HELIX_OK) return ast;
        v->q_alloc_count++;
    }

    double t0 = vk_now_ms();
    memcpy(v->x_map, x, x_bytes);
    double t1 = vk_now_ms();

    struct helix_bk_buf_vk* wn = (struct helix_bk_buf_vk*)w_norm;
    VkDescriptorBufferInfo bi[3 + HELIX_VK_MAX_BATCH_OPS * 3];
    VkWriteDescriptorSet wds[3 + HELIX_VK_MAX_BATCH_OPS * 3];
    bi[0] = (VkDescriptorBufferInfo){ v->x_buf, 0, x_bytes };
    bi[1] = (VkDescriptorBufferInfo){ wn->buf, 0, wn->bytes };
    bi[2] = (VkDescriptorBufferInfo){ v->y_buf, norm_off, x_bytes };
    for (uint32_t b = 0; b < 3; b++) {
        wds[b] = (VkWriteDescriptorSet){
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->norm_ds, b, 0, 1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[b], NULL
        };
    }
    for (uint32_t i = 0; i < n_ops; i++) {
        struct helix_bk_buf_vk* wb = (struct helix_bk_buf_vk*)qkv_ops[i].w_buf;
        uint32_t base = 3u + i * 3u;
        bi[base + 0] = (VkDescriptorBufferInfo){ wb->buf, 0, wb->bytes };
        bi[base + 1] = (VkDescriptorBufferInfo){ v->y_buf, norm_off, x_bytes };
        bi[base + 2] = (VkDescriptorBufferInfo){ v->y_buf, y_off[i], y_sz[i] };
        for (uint32_t b = 0; b < 3; b++) {
            wds[base + b] = (VkWriteDescriptorSet){
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[i], b, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[base + b], NULL
            };
        }
    }
    v->update_ds(v->dev, 3u + n_ops * 3u, wds, 0, NULL);

    uint32_t pc_rn[3]; pc_rn[0] = n_tok; pc_rn[1] = hidden; memcpy(&pc_rn[2], &eps, 4);
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    };

    v->reset_fences(v->dev, 1, &v->q_fence);
    v->reset_cb(v->q_cb, 0);
    VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_ONE_TIME_SUBMIT, NULL };
    v->begin_cb(v->q_cb, &cbbi);

    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pipe_rmsnorm);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->norm_ds, 0, NULL);
    v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_rn), pc_rn);
    v->cmd_dispatch(v->q_cb, n_tok, 1u, 1u);

    v->cmd_barrier(v->q_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);

    for (uint32_t i = 0; i < n_ops; i++) {
        uint32_t pc[3] = { qkv_ops[i].rows, qkv_ops[i].cols, qkv_ops[i].n_tok };
        uint32_t gx = (qkv_ops[i].ggml_type == 12u || qkv_ops[i].ggml_type == 14u)
                          ? qkv_ops[i].rows : ((qkv_ops[i].rows + 63u) / 64u);
        v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[i]);
        v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->q_ds[i], 0, NULL);
        v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        v->cmd_dispatch(v->q_cb, gx, qkv_ops[i].n_tok, 1u);
    }
    v->end_cb(v->q_cb);

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &v->q_cb, 0, NULL };
    VkResult sr = v->q_submit(v->queue, 1, &si, v->q_fence);
    VkResult wr = (sr == VK_SUCCESS) ? v->wait_fences(v->dev, 1, &v->q_fence, 1, 30000000000ULL) : sr;
    double t2 = vk_now_ms();
    if (sr != VK_SUCCESS || wr != VK_SUCCESS) {
        if (sr == VK_ERROR_DEVICE_LOST || wr == VK_ERROR_DEVICE_LOST) v->dev_lost = 1;
        return HELIX_ERR_IO;
    }

    size_t dl = 0;
    for (uint32_t i = 0; i < n_ops; i++) {
        memcpy(qkv_ops[i].y, (const uint8_t*)v->y_map + y_off[i], y_sz[i]);
        dl += y_sz[i];
    }
    double t3 = vk_now_ms();
    v->q_ops += 1u + n_ops;
    v->q_submits += 1;
    v->q_fences += 1;
    v->q_upload_bytes += x_bytes;
    v->q_download_bytes += dl;
    v->q_xfer_ms += (t1 - t0) + (t3 - t2);
    v->q_dispatch_ms += (t2 - t1);
    return HELIX_OK;
}

helix_status_t helix_vk_rmsnorm_ffn_chain(helix_bk_ctx_t* ctx,
                                          const float* x, helix_bk_buf_t* w_norm, float eps,
                                          uint32_t hidden, uint32_t inter, uint32_t n_tok,
                                          uint32_t gate_type, helix_bk_buf_t* w_gate,
                                          uint32_t up_type,   helix_bk_buf_t* w_up,
                                          uint32_t down_type, helix_bk_buf_t* w_down,
                                          float* out) {
    if (!ctx || !x || !w_norm || !out || !w_gate || !w_up || !w_down || !hidden || !inter || !n_tok)
        return HELIX_ERR_INVALID;
    vk_state_t* v = ((struct helix_bk_ctx_vk*)ctx)->vk;
    if (!v || v->dev_lost || !v->pipe_rmsnorm || !v->norm_ds || !v->pipe_silu || !v->silu_ds || !v->cmd_barrier)
        return HELIX_ERR_IO;
    VkPipeline pg = qpipe_for_type(v, gate_type);
    VkPipeline pu = qpipe_for_type(v, up_type);
    VkPipeline pd = qpipe_for_type(v, down_type);
    if (!pg || !pu || !pd) return HELIX_ERR_UNSUPPORTED;

    size_t x_bytes = (size_t)n_tok * hidden * sizeof(float);
    size_t h_bytes = (size_t)n_tok * inter * sizeof(float);
    size_t norm_off = 0;
    size_t gate_off = (norm_off + x_bytes + 255u) & ~(size_t)255u;
    size_t up_off   = (gate_off + h_bytes + 255u) & ~(size_t)255u;
    size_t down_off = (up_off + h_bytes + 255u) & ~(size_t)255u;
    size_t total_y  = down_off + x_bytes;
    if (x_bytes > v->x_cap || total_y > v->y_cap) {
        size_t nx = x_bytes > v->x_cap ? x_bytes : v->x_cap;
        size_t ny = total_y > v->y_cap ? total_y : v->y_cap;
        helix_status_t ast = helix_vk_alloc_scratch(ctx, nx, ny);
        if (ast != HELIX_OK) return ast;
        v->q_alloc_count++;
    }

    double t0 = vk_now_ms();
    memcpy(v->x_map, x, x_bytes);
    double t1 = vk_now_ms();

    struct helix_bk_buf_vk* wn = (struct helix_bk_buf_vk*)w_norm;
    struct helix_bk_buf_vk* wg = (struct helix_bk_buf_vk*)w_gate;
    struct helix_bk_buf_vk* wu = (struct helix_bk_buf_vk*)w_up;
    struct helix_bk_buf_vk* wd = (struct helix_bk_buf_vk*)w_down;
    VkDescriptorBufferInfo bi[14] = {
        { v->x_buf, 0, x_bytes }, { wn->buf, 0, wn->bytes }, { v->y_buf, norm_off, x_bytes },
        { wg->buf, 0, wg->bytes }, { v->y_buf, norm_off, x_bytes }, { v->y_buf, gate_off, h_bytes },
        { wu->buf, 0, wu->bytes }, { v->y_buf, norm_off, x_bytes }, { v->y_buf, up_off,   h_bytes },
        { wd->buf, 0, wd->bytes }, { v->y_buf, gate_off, h_bytes }, { v->y_buf, down_off, x_bytes },
        { v->y_buf, gate_off, h_bytes }, { v->y_buf, up_off, h_bytes },
    };
    VkWriteDescriptorSet wds[14] = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->norm_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[0], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->norm_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[1], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->norm_ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[2], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[3], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[4], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[0], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[5], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[6], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[7], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[1], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[8], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[2], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[9], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[2], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[10], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->q_ds[2], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[11], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->silu_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[12], NULL },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->silu_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[13], NULL },
    };
    v->update_ds(v->dev, 14, wds, 0, NULL);

    uint32_t pc_rn[3]; pc_rn[0] = n_tok; pc_rn[1] = hidden; memcpy(&pc_rn[2], &eps, 4);
    uint32_t pc_gu[3] = { inter, hidden, n_tok };
    uint32_t pc_dn[3] = { hidden, inter, n_tok };
    uint32_t pc_si[1] = { n_tok * inter };
    uint32_t gx_g = (gate_type == 12u || gate_type == 14u) ? inter : ((inter + 63u) / 64u);
    uint32_t gx_u = (up_type == 12u || up_type == 14u) ? inter : ((inter + 63u) / 64u);
    uint32_t gx_d = (down_type == 12u || down_type == 14u) ? hidden : ((hidden + 63u) / 64u);
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    };

    v->reset_fences(v->dev, 1, &v->q_fence);
    v->reset_cb(v->q_cb, 0);
    VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_ONE_TIME_SUBMIT, NULL };
    v->begin_cb(v->q_cb, &cbbi);

    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pipe_rmsnorm);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->norm_ds, 0, NULL);
    v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_rn), pc_rn);
    v->cmd_dispatch(v->q_cb, n_tok, 1u, 1u);
    v->cmd_barrier(v->q_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);

    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pg);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->q_ds[0], 0, NULL);
    v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_gu), pc_gu);
    v->cmd_dispatch(v->q_cb, gx_g, n_tok, 1u);

    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pu);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->q_ds[1], 0, NULL);
    v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_gu), pc_gu);
    v->cmd_dispatch(v->q_cb, gx_u, n_tok, 1u);
    v->cmd_barrier(v->q_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);

    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pipe_silu);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_silu, 0, 1, &v->silu_ds, 0, NULL);
    v->cmd_push(v->q_cb, v->pl_silu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_si), pc_si);
    v->cmd_dispatch(v->q_cb, (pc_si[0] + 63u) / 64u, 1u, 1u);
    v->cmd_barrier(v->q_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);

    v->cmd_bind_pipe(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pd);
    v->cmd_bind_ds(v->q_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl_q, 0, 1, &v->q_ds[2], 0, NULL);
    v->cmd_push(v->q_cb, v->pl_q, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_dn), pc_dn);
    v->cmd_dispatch(v->q_cb, gx_d, n_tok, 1u);

    v->end_cb(v->q_cb);

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &v->q_cb, 0, NULL };
    VkResult sr = v->q_submit(v->queue, 1, &si, v->q_fence);
    VkResult wr = (sr == VK_SUCCESS) ? v->wait_fences(v->dev, 1, &v->q_fence, 1, 30000000000ULL) : sr;
    double t2 = vk_now_ms();
    if (sr != VK_SUCCESS || wr != VK_SUCCESS) {
        if (sr == VK_ERROR_DEVICE_LOST || wr == VK_ERROR_DEVICE_LOST) v->dev_lost = 1;
        return HELIX_ERR_IO;
    }

    memcpy(out, (const uint8_t*)v->y_map + down_off, x_bytes);
    double t3 = vk_now_ms();

    v->q_ops += 5; /* rmsnorm + gate + up + silu_mul + down */
    v->q_submits += 1;
    v->q_fences += 1;
    v->q_upload_bytes += x_bytes;
    v->q_download_bytes += x_bytes;
    v->q_xfer_ms += (t1 - t0) + (t3 - t2);
    v->q_dispatch_ms += (t2 - t1);
    return HELIX_OK;
}
