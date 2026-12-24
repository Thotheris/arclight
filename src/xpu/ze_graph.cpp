#include "xpu/ze_graph.hpp"
#include <stdexcept>

namespace ce::ze {
namespace {
void check(ze_result_t rc, const char *what) {
    if (rc)
        throw ze_error(what, rc);
}
} // namespace
struct ZeRecordedGraph::Impl {
    std::shared_ptr<ZeContext> ctx;
    const ZeLoader &api = ctx->api();
    const Extensions &ext = ctx->device().functions;
    ze_command_list_handle_t commands{};
    ze_graph_handle_t graph{};
    ze_executable_graph_handle_t exec{};
    ze_event_pool_handle_t pool{};
    ze_event_handle_t done{};
    bool closed = false;
    explicit Impl(std::shared_ptr<ZeContext> c) : ctx(std::move(c)) {}
    ~Impl() {
        if (exec)
            ext.zeExecutableGraphDestroyExt(exec);
        if (commands)
            api.zeCommandListDestroy(commands);
        if (graph)
            ext.zeGraphDestroyExt(graph);
        if (done)
            api.zeEventDestroy(done);
        if (pool)
            api.zeEventPoolDestroy(pool);
    }
    bool available() const {
        return ctx->device().advertises("ZE_extension_record_replay_graph") &&
               ((ext.zeGraphCreateExt && ext.zeCommandListBeginCaptureIntoGraphExt) ||
                ext.zeCommandListBeginGraphCaptureExt) &&
               ext.zeCommandListEndGraphCaptureExt && ext.zeGraphInstantiateExt &&
               ext.zeCommandListAppendGraphExt && ext.zeGraphDestroyExt && ext.zeExecutableGraphDestroyExt;
    }
    void capture() {
        auto dev = ctx->device().handle;
        ze_command_queue_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                                  nullptr,
                                  ctx->device().compute_group,
                                  0,
                                  1u << 1,
                                  ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
                                  ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
        check(api.zeCommandListCreateImmediate(ctx->handle(), dev, &d, &commands), "graph stream");
        ze_event_pool_desc_t pd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, 1, 1};
        check(api.zeEventPoolCreate(ctx->handle(), &pd, 1, &dev, &pool), "graph event pool");
        ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, 4, 0};
        check(api.zeEventCreate(pool, &ed, &done), "graph event");
        // BeginGraphCapture creates a new graph. CaptureIntoGraph uses
        // an explicitly created one (supported by the pinned B70 loader).
        if (ext.zeGraphCreateExt && ext.zeCommandListBeginCaptureIntoGraphExt) {
            check(ext.zeGraphCreateExt(ctx->handle(), nullptr, &graph), "create graph");
            check(ext.zeCommandListBeginCaptureIntoGraphExt(commands, graph, nullptr), "begin capture");
        } else
            check(ext.zeCommandListBeginGraphCaptureExt(commands, nullptr), "begin graph");
    }
};
ZeRecordedGraph::ZeRecordedGraph(std::shared_ptr<ZeContext> c, GraphBackend kind) {
    if (!c)
        throw std::invalid_argument("missing graph context");
    p = std::make_unique<Impl>(c);
    if (kind != GraphBackend::Regular && p->available()) {
        try {
            p->capture();
            return;
        } catch (const Error &) {
            if (kind == GraphBackend::Extension)
                throw;
            p = std::make_unique<Impl>(c);
        }
    }
    if (kind == GraphBackend::Extension)
        throw std::runtime_error("graph extension unavailable");
    ze_command_list_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, c->device().compute_group,
                             1u << 3};
    check(c->api().zeCommandListCreate(c->handle(), c->device().handle, &d, &p->commands), "recorded list");
}
ZeRecordedGraph::~ZeRecordedGraph() = default;
GraphBackend ZeRecordedGraph::backend() const {
    return p->done ? GraphBackend::Extension : GraphBackend::Regular;
}
ze_command_list_handle_t ZeRecordedGraph::list() const {
    if (p->closed)
        throw std::logic_error("graph already closed");
    return p->commands;
}
void ZeRecordedGraph::close() {
    auto l = list();
    if (p->done) {
        ze_graph_handle_t captured{};
        check(p->ext.zeCommandListEndGraphCaptureExt(l, nullptr, &captured), "end capture");
        if (p->graph && captured != p->graph)
            throw std::runtime_error("capture identity changed");
        p->graph = captured;
        check(p->ext.zeGraphInstantiateExt(captured, nullptr, &p->exec), "instantiate graph");
    } else
        check(p->api.zeCommandListClose(l), "close recorded list");
    p->closed = true;
}
void ZeRecordedGraph::replay() {
    if (!p->closed)
        throw std::logic_error("unclosed graph");
    if (p->done) {
        check(p->ext.zeCommandListAppendGraphExt(p->commands, p->exec, nullptr, p->done, 0, nullptr),
              "replay graph");
        check(p->api.zeEventHostSynchronize(p->done, UINT64_MAX), "wait for graph");
        check(p->api.zeEventHostReset(p->done), "reset graph event");
    } else {
        auto queue = p->ctx->queue();
        check(p->api.zeCommandQueueExecuteCommandLists(queue, 1, &p->commands, nullptr),
              "submit recorded list");
        check(p->api.zeCommandQueueSynchronize(queue, UINT64_MAX), "wait for recorded list");
    }
}
} // namespace ce::ze
