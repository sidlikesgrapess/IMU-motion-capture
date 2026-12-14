package org.mocap.headcap.proto

import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.sin

/**
 * Minimal 4x4 matrix helpers, column-major like OpenGL / ARCore `Pose.toMatrix` (element (row r, col c) at
 * index `c*4 + r`). Pure Kotlin, allocation-free.
 */
object Mat4 {
    fun identity(out: FloatArray) {
        for (i in 0 until 16) out[i] = 0f
        out[0] = 1f; out[5] = 1f; out[10] = 1f; out[15] = 1f
    }

    /** out = a · b. [out] must not alias [a] or [b]. */
    fun multiply(out: FloatArray, a: FloatArray, b: FloatArray) {
        for (c in 0 until 4) {
            for (r in 0 until 4) {
                var s = 0f
                for (k in 0 until 4) s += a[k * 4 + r] * b[c * 4 + k]
                out[c * 4 + r] = s
            }
        }
    }

    /** Rotation about +Z by [degrees] (right-handed: positive angles turn +X towards +Y). */
    fun rotationZ(out: FloatArray, degrees: Double) {
        identity(out)
        val rad = Math.toRadians(degrees)
        val c = cos(rad).toFloat()
        val s = sin(rad).toFloat()
        // Snap exact multiples of 90° so the frame change is bit-exact.
        val cs = if (kotlin.math.abs(c) < 1e-6f) 0f else c
        val ss = if (kotlin.math.abs(s) < 1e-6f) 0f else s
        out[0] = cs; out[1] = ss // column 0
        out[4] = -ss; out[5] = cs // column 1
    }

    /**
     * T_camera_device for a **back-facing** camera with CameraCharacteristics.SENSOR_ORIENTATION = [sensorOrientationDeg].
     *
     * ARCore `Camera.getPose()` is the physical camera pose: +X right / +Y up "relative to the image readout",
     * −Z along the optical axis. SENSOR_ORIENTATION is the clockwise rotation that makes the sensor image upright in
     * the device's natural (portrait) orientation, which for a rear camera means the camera frame is the Android
     * device frame rotated by −SENSOR_ORIENTATION about Z: R_device_camera = Rz(−s), hence R_camera_device = Rz(+s).
     * Then T_world_device = T_world_camera · T_camera_device. (s = 90 on almost all phones:
     * camera +X = device −Y, camera +Y = device +X.)
     */
    fun cameraFromDevice(out: FloatArray, sensorOrientationDeg: Int) = rotationZ(out, sensorOrientationDeg.toDouble())

    /**
     * Estimates the rear camera's SENSOR_ORIENTATION from ARCore's two poses of the same frame: [worldFromCamera]
     * (`Camera.getPose()`) and [worldFromDisplay] (`Camera.getDisplayOrientedPose()` with display rotation 0, i.e. the
     * device frame). R_camera_display = Rcam^T · Rdisp should be Rz(s); returns s snapped to 0/90/180/270, or −1 if the
     * relative rotation is not a rotation about Z within [toleranceDeg].
     */
    fun estimateSensorOrientation(worldFromCamera: FloatArray, worldFromDisplay: FloatArray, toleranceDeg: Double = 10.0): Int {
        // (Rc^T Rd)(r, c) = sum_k Rc(k, r) * Rd(k, c)
        fun rel(r: Int, c: Int): Double {
            var s = 0.0
            for (k in 0 until 3) s += worldFromCamera[r * 4 + k].toDouble() * worldFromDisplay[c * 4 + k].toDouble()
            return s
        }
        if (rel(2, 2) < Math.cos(Math.toRadians(toleranceDeg))) return -1 // Z axes must coincide
        val deg = Math.toDegrees(kotlin.math.atan2(rel(1, 0), rel(0, 0)))
        val snapped = ((Math.round(deg / 90.0) * 90).toInt() % 360 + 360) % 360
        var diff = kotlin.math.abs(deg - snapped)
        if (diff > 180) diff = 360 - diff
        return if (diff <= toleranceDeg) snapped else -1
    }

    /** Angle (degrees) between the rotation parts of two rigid transforms. */
    fun rotationAngleDeg(a: FloatArray, b: FloatArray): Double {
        // trace(Ra^T Rb) = sum over the 3x3 block of a[i]*b[i]
        var tr = 0.0
        for (c in 0 until 3) for (r in 0 until 3) tr += a[c * 4 + r].toDouble() * b[c * 4 + r].toDouble()
        val cosang = ((tr - 1.0) / 2.0).coerceIn(-1.0, 1.0)
        return Math.toDegrees(acos(cosang))
    }
}
