#include "upscaler.h"
#include <cassert>
#include <cstdio>
#include <vector>

// Test basic API without model (should fail gracefully)
void test_null_context() {
    assert(upscaler_init_from_file(nullptr, UPSCALER_BACKEND_AUTO, -1) == nullptr);
    assert(upscaler_init_from_buffer(nullptr, 0, UPSCALER_BACKEND_AUTO, -1) == nullptr);
    upscaler_free(nullptr); // Should not crash
    printf("test_null_context: PASSED\n");
}

// Test C++ API wrapper
void test_cpp_api() {
    using namespace upscaler;

    Context ctx;
    assert(!ctx); // Should be false before init
    assert(!ctx.init_from_file("nonexistent.gguf", UPSCALER_BACKEND_AUTO, -1));
    assert(!ctx);

    printf("test_cpp_api: PASSED\n");
}

int main() {
    test_null_context();
    test_cpp_api();
    printf("All tests passed!\n");
    return 0;
}