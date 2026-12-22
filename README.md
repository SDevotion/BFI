# Сборка и установка
```
cd vk-bfi-layer
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
cmake --install build --prefix "$HOME/.local"
# установлено:
#  ~/.local/share/vulkan/implicit_layer.d/VkLayer_bfi.json
#  ~/.local/share/vulkan/implicit_layer.d/libVkLayer_bfi.so
```

# Пересборка
```
cd ~/vk-bfi-layer
cmake --build build -j$(nproc)
cmake --install build --prefix "$HOME/.local"
```

# Запуск
```
VK_BFI=1
```

# Лог
```
VK_BFI_LOG=1
```
