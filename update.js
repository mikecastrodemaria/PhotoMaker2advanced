module.exports = {
  run: [{
    method: "shell.run",
    params: {
      message: "git pull"
    }
  }, {
    method: "shell.run",
    params: {
      path: "app",
      message: "git pull"
    }
  }, {
    // Re-copy the latest SDXL switcher script after update
    method: "fs.copy",
    params: {
      src: "app_sdxl_switch2.py",
      dest: "app/app_sdxl_switch2.py"
    }
  }, {
    // Re-apply unicode fix for Windows
    when: "{{platform === 'win32'}}",
    method: "shell.run",
    params: {
      path: "app",
      message: "powershell -Command \"(Get-Content pipeline_t2i_adapter.py) -replace [char]0xFF5C, [char]0x007C | Set-Content pipeline_t2i_adapter.py\""
    }
  }]
}
