package org.mocap.headcap.proto

import org.junit.Assert.assertEquals
import org.junit.Test

class Mat4Test {
    private fun col(m: FloatArray, c: Int) = floatArrayOf(m[c * 4], m[c * 4 + 1], m[c * 4 + 2])

    private fun assertVec(expected: FloatArray, actual: FloatArray) {
        for (i in 0 until 3) assertEquals("component $i", expected[i], actual[i], 1e-6f)
    }

    @Test
    fun multiplyIsColumnMajor() {
        // T = translate(1,2,3); R = rotZ(90). T*R applied to origin = (1,2,3); R*T moves translation to (-2,1,3).
        val t = FloatArray(16).also { Mat4.identity(it); it[12] = 1f; it[13] = 2f; it[14] = 3f }
        val r = FloatArray(16).also { Mat4.rotationZ(it, 90.0) }
        val tr = FloatArray(16)
        val rt = FloatArray(16)
        Mat4.multiply(tr, t, r)
        Mat4.multiply(rt, r, t)
        assertVec(floatArrayOf(1f, 2f, 3f), floatArrayOf(tr[12], tr[13], tr[14]))
        assertVec(floatArrayOf(-2f, 1f, 3f), floatArrayOf(rt[12], rt[13], rt[14]))
    }

    @Test
    fun rotationZ90IsExact() {
        val r = FloatArray(16).also { Mat4.rotationZ(it, 90.0) }
        assertVec(floatArrayOf(0f, 1f, 0f), col(r, 0)) // X → Y
        assertVec(floatArrayOf(-1f, 0f, 0f), col(r, 1)) // Y → −X
        assertEquals(0f, r[0], 0f)
        assertEquals(1f, r[1], 0f)
    }

    /**
     * SENSOR_ORIENTATION = 90 (typical rear camera): camera +X = device −Y, camera +Y = device +X, camera Z = device Z.
     * With T_world_camera = I, the device axes expressed in world must therefore be: X_d = +Y_c, Y_d = −X_c, Z_d = Z_c.
     */
    @Test
    fun cameraToDeviceForSensorOrientation90() {
        val worldFromCamera = FloatArray(16).also { Mat4.identity(it); it[12] = 0.5f; it[13] = 1.5f; it[14] = -2f }
        val camFromDev = FloatArray(16).also { Mat4.cameraFromDevice(it, 90) }
        val worldFromDevice = FloatArray(16)
        Mat4.multiply(worldFromDevice, worldFromCamera, camFromDev)
        assertVec(floatArrayOf(0f, 1f, 0f), col(worldFromDevice, 0))
        assertVec(floatArrayOf(-1f, 0f, 0f), col(worldFromDevice, 1))
        assertVec(floatArrayOf(0f, 0f, 1f), col(worldFromDevice, 2))
        // the origin (camera centre) is unchanged
        assertVec(floatArrayOf(0.5f, 1.5f, -2f), col(worldFromDevice, 3))
        assertEquals(1f, worldFromDevice[15], 0f)
    }

    @Test
    fun cameraToDeviceForSensorOrientation270And0() {
        val cfd = FloatArray(16)
        Mat4.cameraFromDevice(cfd, 270)
        assertVec(floatArrayOf(0f, -1f, 0f), col(cfd, 0)) // X_d = −Y_c
        assertVec(floatArrayOf(1f, 0f, 0f), col(cfd, 1)) // Y_d = +X_c
        Mat4.cameraFromDevice(cfd, 0)
        assertVec(floatArrayOf(1f, 0f, 0f), col(cfd, 0))
        assertVec(floatArrayOf(0f, 1f, 0f), col(cfd, 1))
    }

    @Test
    fun estimateSensorOrientationRoundTrips() {
        // some arbitrary camera pose: rotation about X by 30° then translation
        val c = Math.cos(Math.toRadians(30.0)).toFloat()
        val s = Math.sin(Math.toRadians(30.0)).toFloat()
        val worldFromCamera = floatArrayOf(1f, 0f, 0f, 0f, 0f, c, s, 0f, 0f, -s, c, 0f, 1f, 2f, 3f, 1f)
        for (orient in intArrayOf(0, 90, 180, 270)) {
            val cfd = FloatArray(16).also { Mat4.cameraFromDevice(it, orient) }
            val worldFromDisplay = FloatArray(16)
            Mat4.multiply(worldFromDisplay, worldFromCamera, cfd)
            assertEquals(orient, Mat4.estimateSensorOrientation(worldFromCamera, worldFromDisplay))
            // float matrices: acos near 1 amplifies rounding (~0.03°), hence the 0.1° tolerance
            assertEquals(0.0, Mat4.rotationAngleDeg(worldFromDisplay, worldFromDisplay), 0.1)
            val expected = if (orient > 180) 360.0 - orient else orient.toDouble()
            assertEquals(expected, Mat4.rotationAngleDeg(worldFromCamera, worldFromDisplay), 0.1)
        }
    }

    @Test
    fun estimateRejectsNonZRotation() {
        val a = FloatArray(16).also { Mat4.identity(it) }
        // 90° about X
        val b = floatArrayOf(1f, 0f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, -1f, 0f, 0f, 0f, 0f, 0f, 1f)
        assertEquals(-1, Mat4.estimateSensorOrientation(a, b))
    }
}
