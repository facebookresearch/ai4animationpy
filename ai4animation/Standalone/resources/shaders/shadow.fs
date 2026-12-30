#version 300 es
precision highp float;

in vec2 fragTexCoord;

uniform sampler2D texture0;

void main()
{
    if (texture(texture0, fragTexCoord).a < 0.2)
    {
        discard;
    }
}
