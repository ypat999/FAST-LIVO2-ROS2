#include "LIVMapper.h"

#include <cstdio>
#include <exception>

int main(int argc, char **argv)
{
  try
  {
    rclcpp::init(argc, argv);
    // LIVMapper 内部会自建名为 "laserMapping" 的节点并接管全部 IO，
    // 这里的 node 只用于构造 ImageTransport 入参，必须给真实实例（不能是空指针）。
    auto nh = std::make_shared<rclcpp::Node>("laserMapping_aux");
    image_transport::ImageTransport it_(nh);
    LIVMapper mapper(nh, "laserMapping");
    mapper.initializeSubscribersAndPublishers(nh, it_);
    const int result = mapper.run(nh);
    rclcpp::shutdown();
    return result;
  }
  catch (const std::exception &error)
  {
    std::fprintf(stderr, "[FATAL] %s\n", error.what());
    if (rclcpp::ok()) rclcpp::shutdown();
    return 1;
  }
}
