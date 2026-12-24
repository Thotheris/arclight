#pragma once
#include "ce/model_config.hpp"
#include <string>
namespace ce {
void shootout(const std::string &bf, const std::string &quant, const std::string &qat, KvFormat format,
              const std::string &output, const std::string &reference, bool niah);
}
