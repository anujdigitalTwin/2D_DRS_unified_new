import platform

SYSTEM_OS = platform.system()

print(f"Detected OS: {SYSTEM_OS}")

# =====================================================
# WINDOWS → OPENVINO
# =====================================================

if SYSTEM_OS == "Windows":

    print("Using OpenVINO stump detection")

    from .stump_test_openvino import get_stump_image


# =====================================================
# LINUX → ONNX
# =====================================================

elif SYSTEM_OS == "Linux":

    print("Using ONNX stump detection")

    from .stump_test_onxx import get_stump_image


# =====================================================
# UNSUPPORTED
# =====================================================

else:

    raise Exception(
        f"Unsupported OS: {SYSTEM_OS}"
    )