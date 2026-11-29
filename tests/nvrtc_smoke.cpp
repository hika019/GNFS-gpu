#include "src/driver.hpp"
#include <iostream>
int main(){
    try {
        auto code = gnfs::compile_device_code(8, 9);
        if (code.size() < 4 || code[0] != '\x7f' || code[1] != 'E' || code[2] != 'L' || code[3] != 'F') {
            std::cerr << "NVRTC did not return a CUBIN ELF image\n";
            return 1;
        }
        std::cout << "NVRTC sm_89 compilation OK: " << code.size() << " bytes\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
