module.exports = {
  requires: {
    bundle: "ai"
  },
  run: [
    {
      when: "{{!exists('app')}}",
      method: "shell.run",
      params: {
        message: [
          "git clone https://huggingface.co/spaces/cocktailpeanut/PhotoMaker-V2 app",
        ]
      }
    },
    // Fix unicode character in pipeline that crashes on Windows
    {
      method: "shell.run",
      params: {
        path: "app",
        message: [
          "{{platform === 'win32' ? 'powershell -Command \"(Get-Content pipeline_t2i_adapter.py) -replace [char]0xFF5C, [char]0x007C | Set-Content pipeline_t2i_adapter.py\"' : 'sed -i \"s/\\xef\\xbc\\x9c/|/g\" pipeline_t2i_adapter.py'}}"
        ]
      }
    },
    // Copy the SDXL model switcher script into the app folder
    {
      method: "fs.copy",
      params: {
        src: "app_sdxl_switch2.py",
        dest: "app/app_sdxl_switch2.py"
      }
    },
    {
      when: "{{gpu==='nvidia'}}",
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: "conda install -y anaconda::cudnn --update-deps --force-reinstall"
      }
    },
    {
      method: "script.start",
      params: {
        uri: "torch.js",
        params: {
          venv: "env",
          path: "app",
          // xformers: true
        }
      }
    },
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install gradio==5.49.1 devicetorch",
          "uv pip install -r requirements.txt",
          "uv pip install transformers==4.56.1 numpy==1.26.4 peft==0.17.1 huggingface_hub==0.36"
        ]
      }
    }
  ]
}
