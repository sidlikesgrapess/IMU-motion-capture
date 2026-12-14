plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "org.mocap.headcap"
    compileSdk = 35

    defaultConfig {
        applicationId = "org.mocap.headcap"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Debug-signed release so it can be side-loaded without a keystore; change for distribution.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    androidResources {
        // MediaPipe .task model (experimental face feature) is memory-mapped from assets.
        noCompress.add("task")
    }

    testOptions {
        // The unit tests only exercise pure-Kotlin code (proto/, face/YuvToArgb); no android.* stubs needed.
        unitTests.isReturnDefaultValues = false
    }
}

dependencies {
    // Core
    implementation("com.google.ar:core:1.47.0")
    implementation("androidx.core:core-ktx:1.13.1")

    // Experimental face blendshapes (isolated in org.mocap.headcap.face; default OFF at runtime).
    implementation("com.google.mediapipe:tasks-vision:0.10.14")

    testImplementation("junit:junit:4.13.2")
}
