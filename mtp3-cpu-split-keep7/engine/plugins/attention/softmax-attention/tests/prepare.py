"""What these tests compile and keep, made before their time limit starts (crit_plugins.testing.run_tests): the
page-reading kernels' CUDA variants, side by side (the tests first use them one after another, up to a minute each, 16
minutes after a change of the kernel or its tuning), and FlashInfer's two modules. A variant missing here compiles in
the test that reads it."""
from crit_kernels import build
from test_kernels import LIBRARY_PAGES, PagedKernelTests, _flashinfer

READ = [(64, 0, 0), (64, 0, 1), (64, 1, 0), (64, 2, 0), (64, 3, 0), (128, 0, 0), (128, 0, 1), (128, 1, 0), (128, 2, 0),
        (128, 3, 0), (256, 0, 0), (256, 1, 0), (256, 2, 0), (256, 3, 0), (256, 4, 0), (256, 5, 0)]   # D, KIND, T


def variant(d, kind, tile, **more):
    return {"T": tile, "KIND": kind, "D": d, "DV": d, "W": 0, "S": 0, "VS": 0, "B": 0, "L": 0, "Q": 0, **more}


if __name__ == "__main__":
    case = PagedKernelTests("test_no_library_kernel_by_default_and_flashinfer_on_request")
    case.setUp()
    build.build("paged-kv-attention",
                variants=[variant(*read) for read in READ] + [variant(64, 0, 0, B=1), variant(256, 2, 0, L=1)])
    if _flashinfer():
        for dtype, page in LIBRARY_PAGES:
            case.compare(dtype, page, flashinfer="auto")
