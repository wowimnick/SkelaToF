/* Simulated Femto Bolt: a stand-in k4a.dll (same C API as the Azure Kinect SDK 1.4 / Orbbec K4A wrapper) that plays a
 * .kjrec recording as if it came from a connected sensor. For testing the app's live-sensor path without hardware.
 *
 * Reads fake_bolt.cfg next to the DLL (written by make_fake_bolt.py). Covers only the calls the KJT engine makes.
 * Put a file named "unplugged" next to the DLL to simulate the sensor being unplugged (no device; captures fail).
 * Build (x64 Native Tools prompt): cl /O2 /LD fake_k4a.c /Fe:k4a.dll
 */
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define API __declspec(dllexport)

#pragma pack(push, 1)
typedef struct {
    char magic[8];            /* "FAKEBOLT" */
    wchar_t rec_path[520];    /* .kjrec file */
    uint64_t data_offset;     /* first frame */
    int32_t w, h, n, has_ir;
    float rec_fps, out_fps;
    float params[15];         /* k4a intrinsics order: cx cy fx fy k1..k6 codx cody p2 p1 metric_radius */
    float metric_radius;
    float R_acc[9];           /* accelerometer -> depth rotation (row-major) */
    float acc[3];             /* accelerometer reading at rest (m/s^2, accelerometer frame) */
    int32_t imu;              /* 1: the device has an IMU */
    char serial[32];
} Cfg;
#pragma pack(pop)

typedef struct { float x, y, z; } F3;
typedef struct { float temperature; F3 acc; uint64_t acc_ts; F3 gyro; uint64_t gyro_ts; } ImuSample;
typedef struct { int32_t w, h, stride; uint64_t ts; uint16_t *buf; } Image;
typedef struct { Image *depth, *ir; } Capture;
typedef struct {
    FILE *f; int cams, imu_on; LARGE_INTEGER t0, freq; uint64_t frames_out, imu_out; uint32_t seed;
} Device;

static Cfg cfg;
static int cfg_ok = -1;
static wchar_t dll_dir[MAX_PATH];

static void load_cfg(void) {
    HMODULE m; wchar_t p[MAX_PATH]; FILE *f;
    if (cfg_ok >= 0) return;
    cfg_ok = 0;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCWSTR)&load_cfg, &m);
    GetModuleFileNameW(m, dll_dir, MAX_PATH);
    *wcsrchr(dll_dir, L'\\') = 0;
    swprintf(p, MAX_PATH, L"%s\\fake_bolt.cfg", dll_dir);
    if (_wfopen_s(&f, p, L"rb") == 0) {
        if (fread(&cfg, sizeof cfg, 1, f) == 1 && memcmp(cfg.magic, "FAKEBOLT", 8) == 0) cfg_ok = 1;
        fclose(f);
    }
}

static int unplugged(void) {
    wchar_t p[MAX_PATH];
    swprintf(p, MAX_PATH, L"%s\\unplugged", dll_dir);
    return GetFileAttributesW(p) != INVALID_FILE_ATTRIBUTES;
}

static double now_s(Device *d) {
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (double)(t.QuadPart - d->t0.QuadPart) / (double)d->freq.QuadPart;
}

API uint32_t k4a_device_get_installed_count(void) { load_cfg(); return (cfg_ok == 1 && !unplugged()) ? 1 : 0; }

API int k4a_device_open(uint32_t index, void **out) {
    Device *d;
    load_cfg();
    if (cfg_ok != 1 || index != 0 || unplugged() || !out) return 1;
    d = (Device *)calloc(1, sizeof *d);
    if (_wfopen_s(&d->f, cfg.rec_path, L"rb") != 0) { free(d); return 1; }
    QueryPerformanceFrequency(&d->freq);
    d->seed = 12345;
    *out = d;
    return 0;
}

API void k4a_device_close(void *dev) { Device *d = (Device *)dev; if (d) { fclose(d->f); free(d); } }

API int k4a_device_get_calibration(void *dev, int depth_mode, int color_res, uint8_t *buf) {
    /* k4a_calibration_t: depth camera (128 B), color camera (128 B), extrinsics[4][4] (48 B each), depth_mode, color_res */
    int i;
    float *ext;
    if (!dev || !buf || depth_mode != 2) return 1;  /* only NFOV unbinned is simulated */
    memset(buf, 0, 256 + 16 * 48 + 8);
    for (i = 0; i < 16; i++) {  /* identity extrinsics everywhere ... */
        ext = (float *)(buf + 256 + i * 48);
        ext[0] = ext[4] = ext[8] = 1.0f;
    }
    memcpy(buf + 256 + (3 * 4 + 0) * 48, cfg.R_acc, sizeof cfg.R_acc);  /* ... except accelerometer -> depth */
    ext = (float *)buf;  /* depth camera: its own extrinsics = identity */
    ext[0] = ext[4] = ext[8] = 1.0f;
    *(int32_t *)(buf + 48) = 4;   /* K4A_CALIBRATION_LENS_DISTORTION_MODEL_BROWN_CONRADY */
    *(uint32_t *)(buf + 52) = 14;
    memcpy(buf + 56, cfg.params, sizeof cfg.params);
    *(int32_t *)(buf + 116) = cfg.w;
    *(int32_t *)(buf + 120) = cfg.h;
    *(float *)(buf + 124) = cfg.metric_radius;
    *(int32_t *)(buf + 256 + 16 * 48) = depth_mode;
    *(int32_t *)(buf + 256 + 16 * 48 + 4) = color_res;
    return 0;
}

API int k4a_device_get_serialnum(void *dev, char *buf, size_t *size) {
    size_t need = strlen(cfg.serial) + 1;
    if (!dev || !size) return 1;
    if (!buf || *size < need) { *size = need; return 2; }
    memcpy(buf, cfg.serial, need);
    *size = need;
    return 0;
}

API int k4a_device_start_cameras(void *dev, const void *config) {
    Device *d = (Device *)dev;
    if (!d || d->cams) return 1;
    d->cams = 1;
    d->frames_out = 0;
    QueryPerformanceCounter(&d->t0);
    return 0;
}

API void k4a_device_stop_cameras(void *dev) { if (dev) ((Device *)dev)->cams = 0; }

static Image *new_image(int w, int h, uint64_t ts) {
    Image *im = (Image *)calloc(1, sizeof *im);
    im->w = w; im->h = h; im->stride = w * 2; im->ts = ts;
    im->buf = (uint16_t *)malloc((size_t)w * h * 2);
    return im;
}

API int k4a_device_get_capture(void *dev, void **out, int32_t timeout_ms) {
    /* frames at out_fps in real time; the recording advances at its own rate (rec_fps) and loops */
    Device *d = (Device *)dev;
    double due, wait;
    uint64_t idx, ts, px;
    Capture *c;
    if (!d || !d->cams || !out) return 1;
    if (unplugged()) { Sleep(timeout_ms > 0 ? (timeout_ms < 200 ? timeout_ms : 200) : 0); return 1; }
    due = (double)(d->frames_out + 1) / cfg.out_fps;
    wait = due - now_s(d);
    if (wait > 0) {
        if (timeout_ms >= 0 && wait * 1000 > timeout_ms) { Sleep(timeout_ms); return 2; }
        Sleep((DWORD)(wait * 1000));
    } else if (wait < -0.5) {  /* reader stalled: drop frames like the real device does, keep real time */
        d->frames_out = (uint64_t)(now_s(d) * cfg.out_fps);
    }
    d->frames_out++;
    ts = (uint64_t)(d->frames_out * 1e6 / cfg.out_fps);
    idx = (uint64_t)((double)d->frames_out * cfg.rec_fps / cfg.out_fps) % (uint64_t)cfg.n;
    px = (uint64_t)cfg.w * cfg.h;
    c = (Capture *)calloc(1, sizeof *c);
    c->depth = new_image(cfg.w, cfg.h, ts);
    c->ir = new_image(cfg.w, cfg.h, ts);
    _fseeki64(d->f, (int64_t)(cfg.data_offset + idx * px * 2 * (cfg.has_ir ? 2 : 1)), SEEK_SET);
    fread(c->depth->buf, 2, px, d->f);
    if (cfg.has_ir) fread(c->ir->buf, 2, px, d->f);
    else {  /* recording without IR: a flat placeholder (switch "Use IR" off in the app for such recordings) */
        uint64_t i;
        for (i = 0; i < px; i++) c->ir->buf[i] = c->depth->buf[i] ? 200 : 0;
    }
    *out = c;
    return 0;
}

API void *k4a_capture_get_depth_image(void *cap) { return cap ? ((Capture *)cap)->depth : NULL; }
API void *k4a_capture_get_ir_image(void *cap) { return cap ? ((Capture *)cap)->ir : NULL; }
API void k4a_image_release(void *img) { (void)img; /* owned by the capture */ }

API void k4a_capture_release(void *cap) {
    Capture *c = (Capture *)cap;
    if (!c) return;
    free(c->depth->buf); free(c->depth); free(c->ir->buf); free(c->ir); free(c);
}

API uint8_t *k4a_image_get_buffer(void *img) { return img ? (uint8_t *)((Image *)img)->buf : NULL; }
API int k4a_image_get_width_pixels(void *img) { return img ? ((Image *)img)->w : 0; }
API int k4a_image_get_height_pixels(void *img) { return img ? ((Image *)img)->h : 0; }
API int k4a_image_get_stride_bytes(void *img) { return img ? ((Image *)img)->stride : 0; }
API uint64_t k4a_image_get_device_timestamp_usec(void *img) { return img ? ((Image *)img)->ts : 0; }

API int k4a_device_start_imu(void *dev) {
    Device *d = (Device *)dev;
    if (!d || !d->cams || !cfg.imu) return 1;
    d->imu_on = 1;
    d->imu_out = (uint64_t)(now_s(d) * 1600.0);
    return 0;
}

API void k4a_device_stop_imu(void *dev) { if (dev) ((Device *)dev)->imu_on = 0; }

static float noise(Device *d) {  /* ~N(0, 0.02 m/s^2) */
    float s = 0; int i;
    for (i = 0; i < 4; i++) { d->seed = d->seed * 1664525u + 1013904223u; s += (float)(d->seed >> 8) / 16777216.0f - 0.5f; }
    return s * 0.035f;
}

API int k4a_device_get_imu_sample(void *dev, ImuSample *s, int32_t timeout_ms) {
    /* 1.6 kHz accelerometer at rest (plus a little noise); returns timeout when caught up with real time */
    Device *d = (Device *)dev;
    if (!d || !d->imu_on || !s) return 1;
    if (unplugged()) return 1;
    if (d->imu_out >= (uint64_t)(now_s(d) * 1600.0)) { if (timeout_ms > 0) Sleep(1); return 2; }
    d->imu_out++;
    memset(s, 0, sizeof *s);
    s->temperature = 35.0f;
    s->acc.x = cfg.acc[0] + noise(d); s->acc.y = cfg.acc[1] + noise(d); s->acc.z = cfg.acc[2] + noise(d);
    s->acc_ts = s->gyro_ts = (uint64_t)(d->imu_out * 625);
    return 0;
}

BOOL WINAPI DllMain(HINSTANCE h, DWORD r, LPVOID p) { (void)h; (void)r; (void)p; return TRUE; }
