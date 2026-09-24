"""FLIR Blackfly capture through the optional PySpin/Spinnaker SDK."""

import importlib

import cv2


class BlackflyCamera:
    """Open a Blackfly by PySpin index and return detached BGR frames."""

    def __init__(self, cam_index=0):
        self.cam_index = cam_index
        self.system = None
        self.cam_list = None
        self.cam = None
        self.initialized = False
        self._spin = None
        self._camera_initialized = False
        self._acquisition_started = False

    def _set_enum(self, nodemap, node_name, entry_name):
        spin = self._spin
        node = spin.CEnumerationPtr(nodemap.GetNode(node_name))
        if not spin.IsAvailable(node) or not spin.IsWritable(node):
            return
        entry = node.GetEntryByName(entry_name)
        if spin.IsAvailable(entry) and spin.IsReadable(entry):
            node.SetIntValue(entry.GetValue())

    def _set_bool(self, nodemap, node_name, value):
        spin = self._spin
        node = spin.CBooleanPtr(nodemap.GetNode(node_name))
        if spin.IsAvailable(node) and spin.IsWritable(node):
            node.SetValue(bool(value))

    def _set_float(self, nodemap, node_name, value):
        spin = self._spin
        node = spin.CFloatPtr(nodemap.GetNode(node_name))
        if spin.IsAvailable(node) and spin.IsWritable(node):
            node.SetValue(max(node.GetMin(), min(float(value), node.GetMax())))

    def _set_int(self, nodemap, node_name, value):
        spin = self._spin
        node = spin.CIntegerPtr(nodemap.GetNode(node_name))
        if spin.IsAvailable(node) and spin.IsWritable(node):
            node.SetValue(max(node.GetMin(), min(int(value), node.GetMax())))

    def _set_int_min(self, nodemap, node_name):
        spin = self._spin
        node = spin.CIntegerPtr(nodemap.GetNode(node_name))
        if spin.IsAvailable(node) and spin.IsWritable(node):
            node.SetValue(node.GetMin())

    def _require_roi(self, nodemap):
        expected = {'Width': 1920, 'Height': 1200,
                    'OffsetX': 1040, 'OffsetY': 900}
        actual = {}
        for name in expected:
            node = self._spin.CIntegerPtr(nodemap.GetNode(name))
            if not self._spin.IsAvailable(node) or not self._spin.IsReadable(node):
                raise RuntimeError(f'FLIR 相機 ROI 設定無法讀取 {name}。')
            actual[name] = node.GetValue()
        if actual != expected:
            raise RuntimeError(
                f'FLIR 相機 ROI 設定未成功：要求 {expected}，實際 {actual}。'
            )

    def _require_bgr8(self, nodemap):
        spin = self._spin
        node = spin.CEnumerationPtr(nodemap.GetNode('PixelFormat'))
        if not spin.IsAvailable(node) or not spin.IsReadable(node):
            raise RuntimeError('FLIR 相機無法確認 PixelFormat 為 BGR8。')
        entry = node.GetEntryByName('BGR8')
        if (not spin.IsAvailable(entry) or not spin.IsReadable(entry)
                or node.GetIntValue() != entry.GetValue()):
            raise RuntimeError('FLIR 相機無法套用 PixelFormat BGR8。')

    def open(self):
        if self.initialized:
            return
        try:
            try:
                self._spin = importlib.import_module('PySpin')
            except ImportError as exc:
                raise RuntimeError(
                    '無法載入 FLIR/Blackfly 的 PySpin。'
                    '請安裝與目前 Python 及 Spinnaker SDK 版本相容的 PySpin wheel。'
                ) from exc

            self.system = self._spin.System.GetInstance()
            self.cam_list = self.system.GetCameras()
            count = self.cam_list.GetSize()
            if count == 0:
                raise RuntimeError(
                    '找不到 FLIR/Blackfly 相機。請確認相機供電與 USB/網路連線。'
                )
            if self.cam_index < 0 or self.cam_index >= count:
                raise RuntimeError(
                    f'相機索引 {self.cam_index} 超出範圍'
                    f'（偵測到 {count} 台 FLIR 相機）。'
                )

            self.cam = self.cam_list[self.cam_index]
            # Native calls may acquire resources before raising.
            self._camera_initialized = True
            self.cam.Init()
            nodemap = self.cam.GetNodeMap()

            self._set_enum(nodemap, 'AcquisitionMode', 'Continuous')
            self._set_bool(nodemap, 'AcquisitionFrameRateEnable', False)

            self._set_enum(nodemap, 'ExposureMode', 'Timed')
            self._set_enum(nodemap, 'ExposureAuto', 'Off')
            self._set_float(nodemap, 'ExposureTime', 16675.0)

            self._set_enum(nodemap, 'GainSelector', 'All')
            self._set_enum(nodemap, 'GainAuto', 'Off')
            self._set_float(nodemap, 'Gain', 4.0)

            self._set_bool(nodemap, 'GammaEnable', True)
            self._set_float(nodemap, 'Gamma', 0.4)

            self._set_enum(nodemap, 'BlackLevelSelector', 'All')
            self._set_float(nodemap, 'BlackLevel', 0.0)

            self._set_enum(nodemap, 'BalanceWhiteAuto', 'Off')
            self._set_enum(nodemap, 'BalanceRatioSelector', 'Red')
            self._set_float(nodemap, 'BalanceRatio', 1.9)

            self._set_bool(nodemap, 'SaturationEnable', True)
            self._set_float(nodemap, 'Saturation', 0.53)

            # GenICam ROI limits depend on the current offsets. Clear a
            # previous SpinView ROI before sizing this inspection window.
            self._set_int_min(nodemap, 'OffsetX')
            self._set_int_min(nodemap, 'OffsetY')
            self._set_int(nodemap, 'Width', 1920)
            self._set_int(nodemap, 'Height', 1200)
            self._set_int(nodemap, 'OffsetX', 1040)
            self._set_int(nodemap, 'OffsetY', 900)
            self._require_roi(nodemap)

            self._set_enum(nodemap, 'PixelFormat', 'BGR8')
            self._require_bgr8(nodemap)
            self._set_int(nodemap, 'DeviceLinkThroughputLimit', 43000000)

            stream_nodes = self.cam.GetTLStreamNodeMap()
            self._set_enum(stream_nodes, 'StreamBufferHandlingMode', 'NewestOnly')

            self._acquisition_started = True
            self.cam.BeginAcquisition()
            self.initialized = True
        except Exception:
            self.release()
            raise

    def is_opened(self):
        return self.initialized

    def read(self):
        if not self.initialized:
            return False, None
        try:
            image = self.cam.GetNextImage(1000)
        except self._spin.SpinnakerException as exc:
            code = getattr(exc, 'errorcode', None)
            timeout_code = getattr(self._spin, 'SPINNAKER_ERR_TIMEOUT', None)
            message = str(exc).casefold()
            if ((code is not None and code == timeout_code)
                    or 'timeout' in message or 'timed out' in message):
                return False, None
            raise RuntimeError(f'FLIR 相機取像失敗：{exc}') from exc

        try:
            if not image.IsValid() or image.IsIncomplete():
                return False, None
            # GetNDArray may point into SDK-owned memory. Detach it before Release.
            frame = image.GetNDArray().copy()
        finally:
            image.Release()

        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 1:
            frame = cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
        if (frame.ndim != 3 or frame.shape[2] != 3
                or frame.shape[0] == 0 or frame.shape[1] == 0):
            raise RuntimeError('FLIR 相機影像格式錯誤：預期 H×W×3 的 BGR 影像。')
        return True, frame

    def release(self):
        self.initialized = False
        camera = self.cam
        self.cam = None
        if camera is not None:
            if self._acquisition_started:
                try:
                    camera.EndAcquisition()
                except Exception:
                    pass
            if self._camera_initialized:
                try:
                    camera.DeInit()
                except Exception:
                    pass
        self._acquisition_started = False
        self._camera_initialized = False
        del camera

        camera_list = self.cam_list
        self.cam_list = None
        if camera_list is not None:
            try:
                camera_list.Clear()
            except Exception:
                pass

        system = self.system
        self.system = None
        if system is not None:
            try:
                system.ReleaseInstance()
            except Exception:
                pass
        self._spin = None
