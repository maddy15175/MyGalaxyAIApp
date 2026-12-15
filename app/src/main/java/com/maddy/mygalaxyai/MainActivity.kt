package com.maddy.mygalaxyai

import android.app.Activity
import android.os.Bundle
import android.view.ViewGroup
import android.widget.*
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MainActivity : Activity() {
    private lateinit var output: TextView
    private lateinit var backendGroup: RadioGroup
    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 24, 24, 24)
        }
        page.addView(TextView(this).apply { text = "My Galaxy AI"; textSize = 26f })
        page.addView(TextView(this).apply {
            text = "Run a TensorFlow Lite model locally on your device."
            textSize = 15f
        })
        backendGroup = RadioGroup(this).apply {
            orientation = RadioGroup.VERTICAL
            addView(RadioButton(this@MainActivity).apply { id = CPU_ID; text = "CPU" })
            addView(RadioButton(this@MainActivity).apply { id = GPU_ID; text = "GPU delegate" })
            addView(RadioButton(this@MainActivity).apply { id = NNAPI_ID; text = "Android NNAPI (may use NPU)" })
            check(CPU_ID)
        }
        page.addView(backendGroup)
        page.addView(Button(this).apply {
            text = "Run model"
            setOnClickListener { runModel() }
        })
        output = TextView(this).apply {
            text = "Add app/src/main/assets/model.tflite to run inference."
            textSize = 14f
        }
        page.addView(output)
        setContentView(ScrollView(this).apply {
            addView(page, ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ))
        })
    }

    private fun runModel() {
        closeInterpreter()
        try {
            val bytes = assets.open("model.tflite").use { it.readBytes() }
            val model = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
            model.put(bytes)
            model.rewind()
            val options = Interpreter.Options()
            when (backendGroup.checkedRadioButtonId) {
                GPU_ID -> {
                    try {
                        gpuDelegate = GpuDelegate()
                        options.addDelegate(gpuDelegate)
                    } catch (gpuError: Exception) {
                        gpuDelegate?.close()
                        gpuDelegate = null
                        output.text = "GPU unavailable; using CPU instead. " + gpuError.message
                    }
                }
                NNAPI_ID -> options.setUseNNAPI(true)
            }
            try {
                interpreter = Interpreter(model, options)
                executeInference()
            } catch (backendError: Exception) {
                if (backendGroup.checkedRadioButtonId == GPU_ID ||
                    backendGroup.checkedRadioButtonId == NNAPI_ID) {
                    closeInterpreter()
                    val cpuOptions = Interpreter.Options()
                    interpreter = Interpreter(model, cpuOptions)
                    output.text = "Selected backend failed; retrying on CPU.\n"
                    executeInference()
                } else throw backendError
            }
        } catch (e: Exception) {
            output.text = "Could not run model: " + e.javaClass.simpleName + ": " + e.message +
                "\nCheck that model.tflite exists and uses supported FLOAT32 tensors."
            closeInterpreter()
        }
    }

    private fun executeInference() {
        val engine = interpreter ?: error("Interpreter not initialized")
        require(engine.inputTensorCount > 0 && engine.outputTensorCount > 0) {
            "Model needs at least one input and one output."
        }
        val inputTensor = engine.getInputTensor(0)
        val outputTensor = engine.getOutputTensor(0)
        require(inputTensor.dataType() == DataType.FLOAT32 &&
            outputTensor.dataType() == DataType.FLOAT32) {
            "Starter supports FLOAT32 input and output only."
        }
        val shape = inputTensor.shape()
        require(shape.all { it > 0 }) { "Dynamic input dimensions are not supported." }
        val input = ByteBuffer.allocateDirect(inputTensor.numBytes()).order(ByteOrder.nativeOrder())
        repeat(inputTensor.numBytes() / 4) { input.putFloat(0f) }
        input.rewind()
        val result = ByteBuffer.allocateDirect(outputTensor.numBytes()).order(ByteOrder.nativeOrder())
        engine.run(input, result)
        result.rewind()
        val values = (0 until minOf(outputTensor.numBytes() / 4, 10)).map { result.float }
        output.text = buildString {
            appendLine("Inference completed.")
            appendLine("Input shape: " + shape.contentToString())
            appendLine("Output shape: " + outputTensor.shape().contentToString())
            appendLine("First output values:")
            values.forEachIndexed { i, v -> appendLine("[$i] $v") }
            append("\nZero-filled input is only a smoke test. Add task-specific preprocessing.")
        }
    }

    private fun closeInterpreter() {
        try { interpreter?.close() } catch (_: Exception) {}
        interpreter = null
        try { gpuDelegate?.close() } catch (_: Exception) {}
        gpuDelegate = null
    }

    override fun onDestroy() {
        closeInterpreter()
        super.onDestroy()
    }

    companion object {
        private const val CPU_ID = 1001
        private const val GPU_ID = 1002
        private const val NNAPI_ID = 1003
    }
}
